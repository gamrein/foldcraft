//! Native `eframe` desktop application shell implementing the Pepakura/Artcraft-style
//! Split-View workspace (textured 3D viewport left, textured 2D pattern sheet right,
//! compact single-row icon toolbar, dedicated 3D/2D viewport header bars, calm 3-tab
//! sidebar without hover jitter, bottom-left viewport hover HUD pills, and a contextual
//! 2D selection action bar).

use std::path::Path;
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::time::{Duration, Instant};

use eframe::egui::{self, Color32, Key, Modifiers, PointerButton, Sense, Vec2 as EguiVec2};
use foldcraft_core::{
    Command, CommandEngine, FlapConfig, FlapSideRule, FlapStyle, IslandFlapAction, MultiFlapAction,
    ScaleAxis, UnfoldStrategy,
};
use foldcraft_math::Vec2;
use foldcraft_viewport::{
    AppController, IslandAlignMode, PaperPreset, Rect2, SampleModel, ToolMode, UiTheme,
    UnfoldPreset, palette,
};

use crate::icons::{Icon, icon_accent_button, icon_button, icon_selectable, icon_tab, paint_hover_pill};
use crate::painter::{paint_scene_2d, paint_scene_3d, rect_to_viewport, to_color32};

/// Active tab inside the right-hand inspector sidebar (3 calm, scroll-friendly tabs).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum SidebarTab {
    #[default]
    Unfold,
    View,
    PrintInfo,
}

/// Deferred long-running operation so egui paints a visible spinner + hourglass cursor.
#[derive(Debug, Clone)]
enum PendingTask {
    OpenFile(std::path::PathBuf),
    Unfold,
    Scale { axis: ScaleAxis, target_mm: f64 },
    StripOneSidePreset,
    ExportPdf(std::path::PathBuf),
    ExportGuidePdf(std::path::PathBuf),
}

impl PendingTask {
    fn label(&self) -> &'static str {
        match self {
            Self::OpenFile(_) => "Lade 3D-Modell / Projekt…",
            Self::Unfold => "Wickle Modell ab…",
            Self::Scale { .. } => "Skaliere Modell…",
            Self::StripOneSidePreset => "Wende Streifen-Preset an…",
            Self::ExportPdf(_) => "Exportiere Schnittbogen-PDF…",
            Self::ExportGuidePdf(_) => "Erstelle Bauanleitungs-PDF…",
        }
    }

    fn runs_in_background(&self) -> bool {
        matches!(
            self,
            Self::Unfold | Self::Scale { .. } | Self::StripOneSidePreset
        )
    }
}

struct BackgroundJob {
    label: String,
    started_at: Instant,
    rx: Receiver<(CommandEngine, String)>,
}

/// Root desktop application implementing `eframe::App`.
pub struct FoldCraftApp {
    ctrl: AppController,
    flap_draft: FlapConfig,
    custom_page_w: f64,
    custom_page_h: f64,
    custom_margin: f64,
    island_spacing_draft: f64,
    strategy_draft: UnfoldStrategy,
    side_rule_draft: FlapSideRule,
    max_bend_draft: f64,
    min_width_draft: f64,
    small_island_mm_draft: f64,
    small_island_cells_draft: usize,
    flat_angle_draft: f64,
    cutout_clearance_draft: f64,
    paper_thickness_draft: f64,
    separate_backing_draft: bool,
    group_identical_draft: bool,
    auto_align_draft: bool,
    show_washer_dialog: bool,
    washer_outer_mm: f64,
    washer_inner_mm: f64,
    washer_thick_mm: f64,
    washer_count: usize,
    preset_name_input: String,
    selected_preset_name: Option<String>,
    auto_reunfold: bool,
    sidebar_tab: SidebarTab,
    show_inspector: bool,
    show_shortcuts_window: bool,
    confirm_close_open: bool,
    allow_close_now: bool,
    gpu_textures: Vec<Option<egui::TextureHandle>>,
    uploaded_mesh_gen: u64,
    applied_theme: Option<UiTheme>,
    last_vp_2d: Option<Rect2>,
    last_page_cols: usize,
    last_page_rows: usize,
    last_overlap_count: usize,
    last_margin_warn_count: usize,
    pdf_page_range_input: String,
    pending_task: Option<PendingTask>,
    pending_task_frames: u8,
    background_job: Option<BackgroundJob>,
}

impl FoldCraftApp {
    pub fn new(initial_file: Option<&Path>) -> Self {
        let mut ctrl = AppController::default();
        if let Some(path) = initial_file
            && let Err(err) = ctrl.open_mesh_file(path)
        {
            ctrl.status_message = err;
        }
        let cfg = ctrl.document().config;
        Self {
            ctrl,
            flap_draft: cfg.flaps,
            custom_page_w: cfg.page_width_mm,
            custom_page_h: cfg.page_height_mm,
            custom_margin: cfg.page_margin_mm,
            island_spacing_draft: cfg.island_spacing_mm,
            strategy_draft: cfg.strategy,
            side_rule_draft: cfg.flaps.side_rule,
            max_bend_draft: cfg.strip_max_bend_deg,
            min_width_draft: cfg.min_strip_width_mm,
            small_island_mm_draft: cfg.small_island_max_mm,
            small_island_cells_draft: cfg.small_island_max_cells,
            flat_angle_draft: cfg.flat_angle_threshold_deg,
            cutout_clearance_draft: cfg.cutout_clearance_mm,
            paper_thickness_draft: cfg.paper_thickness_mm,
            separate_backing_draft: cfg.separate_backing_sheets,
            group_identical_draft: cfg.group_identical_islands,
            auto_align_draft: cfg.auto_align_islands,
            show_washer_dialog: false,
            washer_outer_mm: 15.0,
            washer_inner_mm: 8.4,
            washer_thick_mm: 1.5,
            washer_count: 2,
            preset_name_input: String::new(),
            selected_preset_name: None,
            auto_reunfold: false,
            sidebar_tab: SidebarTab::Unfold,
            show_inspector: true,
            show_shortcuts_window: false,
            confirm_close_open: false,
            allow_close_now: false,
            gpu_textures: Vec::new(),
            uploaded_mesh_gen: u64::MAX,
            applied_theme: None,
            last_vp_2d: None,
            last_page_cols: 1,
            last_page_rows: 1,
            last_overlap_count: 0,
            last_margin_warn_count: 0,
            pdf_page_range_input: String::new(),
            pending_task: None,
            pending_task_frames: 0,
            background_job: None,
        }
    }

    fn draft_as_preset(&self, name: &str) -> UnfoldPreset {
        UnfoldPreset {
            name: name.to_string(),
            builtin: false,
            strategy: self.strategy_draft,
            side_rule: self.side_rule_draft,
            max_bend_deg: self.max_bend_draft,
            min_strip_width_mm: self.min_width_draft,
            small_island_max_mm: self.small_island_mm_draft,
            small_island_max_cells: self.small_island_cells_draft,
            flat_angle_threshold_deg: self.flat_angle_draft,
            auto_align_islands: self.auto_align_draft,
        }
    }

    fn load_preset_into_draft(&mut self, preset: &UnfoldPreset) {
        self.strategy_draft = preset.strategy;
        self.side_rule_draft = preset.side_rule;
        self.max_bend_draft = preset.max_bend_deg;
        self.min_width_draft = preset.min_strip_width_mm;
        self.small_island_mm_draft = preset.small_island_max_mm;
        self.small_island_cells_draft = preset.small_island_max_cells;
        self.flat_angle_draft = preset.flat_angle_threshold_deg;
        self.auto_align_draft = preset.auto_align_islands;
        self.selected_preset_name = Some(preset.name.clone());
        if !preset.builtin {
            self.preset_name_input = preset.name.clone();
        }
    }

    fn sync_draft_from_document(&mut self) {
        let cfg = self.ctrl.document().config;
        self.flap_draft = cfg.flaps;
        self.custom_page_w = cfg.page_width_mm;
        self.custom_page_h = cfg.page_height_mm;
        self.custom_margin = cfg.page_margin_mm;
        self.island_spacing_draft = cfg.island_spacing_mm;
        self.strategy_draft = cfg.strategy;
        self.side_rule_draft = cfg.flaps.side_rule;
        self.max_bend_draft = cfg.strip_max_bend_deg;
        self.min_width_draft = cfg.min_strip_width_mm;
        self.small_island_mm_draft = cfg.small_island_max_mm;
        self.small_island_cells_draft = cfg.small_island_max_cells;
        self.flat_angle_draft = cfg.flat_angle_threshold_deg;
        self.cutout_clearance_draft = cfg.cutout_clearance_mm;
        self.paper_thickness_draft = cfg.paper_thickness_mm;
        self.separate_backing_draft = cfg.separate_backing_sheets;
        self.group_identical_draft = cfg.group_identical_islands;
        self.auto_align_draft = cfg.auto_align_islands;
    }

    fn has_pending_unfold(&self) -> bool {
        let doc_cfg = self.ctrl.document().config;
        self.strategy_draft != doc_cfg.strategy
            || self.side_rule_draft != doc_cfg.flaps.side_rule
            || (self.max_bend_draft - doc_cfg.strip_max_bend_deg).abs() > 1e-3
            || (self.min_width_draft - doc_cfg.min_strip_width_mm).abs() > 1e-3
            || (self.small_island_mm_draft - doc_cfg.small_island_max_mm).abs() > 1e-3
            || self.small_island_cells_draft != doc_cfg.small_island_max_cells
            || (self.flat_angle_draft - doc_cfg.flat_angle_threshold_deg).abs() > 1e-3
            || (self.cutout_clearance_draft - doc_cfg.cutout_clearance_mm).abs() > 1e-3
            || (self.paper_thickness_draft - doc_cfg.paper_thickness_mm).abs() > 1e-3
            || self.separate_backing_draft != doc_cfg.separate_backing_sheets
            || self.group_identical_draft != doc_cfg.group_identical_islands
            || self.auto_align_draft != doc_cfg.auto_align_islands
    }

    fn is_busy(&self) -> bool {
        self.pending_task.is_some() || self.background_job.is_some()
    }

    fn queue_task(&mut self, task: PendingTask) {
        if self.background_job.is_some() {
            return;
        }
        if task.runs_in_background() {
            self.start_background_task(task);
        } else {
            self.pending_task = Some(task);
            self.pending_task_frames = 0;
        }
    }

    fn start_background_task(&mut self, task: PendingTask) {
        self.ctrl.prepare_background_command();
        let mut bg_engine = self.ctrl.engine.clone();
        let label = task.label().to_string();
        let (tx, rx) = mpsc::channel();

        let (
            strategy,
            side_rule,
            max_bend,
            min_w,
            small_mm,
            small_cells,
            flat_deg,
            clearance_mm,
            paper_mm,
            separate_backing,
            group_identical,
            auto_align,
        ) = (
            self.strategy_draft,
            self.side_rule_draft,
            self.max_bend_draft,
            self.min_width_draft,
            self.small_island_mm_draft,
            self.small_island_cells_draft,
            self.flat_angle_draft,
            self.cutout_clearance_draft,
            self.paper_thickness_draft,
            self.separate_backing_draft,
            self.group_identical_draft,
            self.auto_align_draft,
        );

        std::thread::spawn(move || {
            let status = match task {
                PendingTask::Unfold => {
                    let mut cfg = bg_engine.document().config;
                    cfg.strategy = strategy;
                    cfg.flaps.side_rule = side_rule;
                    cfg.strip_max_bend_deg = max_bend.clamp(0.0, 180.0);
                    cfg.min_strip_width_mm = min_w.clamp(0.0, 100.0);
                    cfg.small_island_max_mm = small_mm.clamp(0.0, 200.0);
                    cfg.small_island_max_cells = small_cells.min(128);
                    cfg.flat_angle_threshold_deg = flat_deg.clamp(0.1, 45.0);
                    cfg.cutout_clearance_mm = clearance_mm.clamp(0.0, 5.0);
                    cfg.paper_thickness_mm = paper_mm.clamp(0.05, 2.0);
                    cfg.separate_backing_sheets = separate_backing;
                    cfg.group_identical_islands = group_identical;
                    cfg.auto_align_islands = auto_align;
                    match bg_engine.execute(Command::UpdateConfig(cfg)) {
                        Ok(()) => {
                            let (islands, flaps) =
                                bg_engine.document().pattern.as_ref().map_or((0, 0), |p| {
                                    (p.islands.len(), p.total_flap_count())
                                });
                            format!(
                                "Neu abgewickelt ({}): {islands} Insel(n), {flaps} Lasche(n)",
                                strategy.label()
                            )
                        }
                        Err(err) => format!("Abwicklungs-Fehler: {err}"),
                    }
                }
                PendingTask::Scale { axis, target_mm } => {
                    match bg_engine.execute(Command::SetTargetDimension { axis, target_mm }) {
                        Ok(()) => format!("{} auf {target_mm:.1} mm skaliert", axis.label()),
                        Err(err) => format!("Maßstab-Fehler: {err}"),
                    }
                }
                PendingTask::StripOneSidePreset => {
                    let mut cfg = bg_engine.document().config;
                    cfg.strategy = UnfoldStrategy::Strips;
                    cfg.auto_align_islands = true;
                    cfg.flaps.enabled = true;
                    cfg.flaps.side_rule = FlapSideRule::OneSideTop;
                    match bg_engine.execute(Command::UpdateConfig(cfg)) {
                        Ok(()) => {
                            let (islands, flaps) =
                                bg_engine.document().pattern.as_ref().map_or((0, 0), |p| {
                                    (p.islands.len(), p.total_flap_count())
                                });
                            format!(
                                "Streifen + Einseitige Laschen (Oben): {islands} Streifen, {flaps} Laschen"
                            )
                        }
                        Err(err) => format!("Preset-Fehler: {err}"),
                    }
                }
                PendingTask::OpenFile(_)
                | PendingTask::ExportPdf(_)
                | PendingTask::ExportGuidePdf(_) => String::new(),
            };
            let _ = tx.send((bg_engine, status));
        });

        self.background_job = Some(BackgroundJob {
            label,
            started_at: Instant::now(),
            rx,
        });
    }

    fn apply_pending_unfold(&mut self) {
        self.queue_task(PendingTask::Unfold);
    }

    fn run_pending_task(&mut self, task: PendingTask) {
        match task {
            PendingTask::OpenFile(path) => {
                if !self.ensure_freecad_for_step(&path) {
                    return;
                }
                if let Err(err) = self.ctrl.open_mesh_file(&path) {
                    self.ctrl.status_message = err;
                } else {
                    self.sync_draft_from_document();
                }
            }
            PendingTask::ExportPdf(path) => {
                if let Err(err) = self.ctrl.export_pdf_file(&path) {
                    self.ctrl.status_message = err;
                }
            }
            PendingTask::ExportGuidePdf(path) => {
                if let Err(err) = self.ctrl.export_guide_pdf_file(&path) {
                    self.ctrl.status_message = err;
                }
            }
            PendingTask::Unfold | PendingTask::Scale { .. } | PendingTask::StripOneSidePreset => {}
        }
    }

    fn has_2d_context_selection(&self) -> bool {
        !self.ctrl.interaction.selected_flap_edges.is_empty()
            || !self.ctrl.interaction.all_selected_islands().is_empty()
    }

    fn format_hover_summary(&self) -> Option<String> {
        let mut parts: Vec<String> = Vec::with_capacity(4);
        if let Some(fid) = self.ctrl.interaction.hovered_face
            && let Some(comp) = self
                .ctrl
                .document()
                .mesh
                .as_ref()
                .and_then(|m| m.face_component_name(fid))
        {
            parts.push(comp.to_string());
        }
        if let Some(iid) = self.ctrl.interaction.hovered_island {
            parts.push(format!("Insel #{}", iid + 1));
        }
        if let Some(eid) = self.ctrl.interaction.hovered_edge {
            let pat = self.ctrl.document().pattern.as_ref();
            let is_cut = pat.is_some_and(|p| p.cut_edges.contains(&eid));
            let pair_id = pat.and_then(|p| {
                p.islands
                    .iter()
                    .flat_map(|i| i.edges.iter())
                    .find(|e| e.mesh_edge_id == eid)
                    .and_then(|e| e.pair_id)
            });
            let state = if is_cut { "Schnittnaht" } else { "Faltkante" };
            if let Some(pid) = pair_id {
                parts.push(format!("Kante #{eid} (Paar {pid} · {state})"));
            } else {
                parts.push(format!("Kante #{eid} ({state})"));
            }
        }
        if let Some(fid) = self.ctrl.interaction.hovered_face {
            parts.push(format!("Dreieck #{fid}"));
        }
        if parts.is_empty() {
            None
        } else {
            Some(parts.join("  ·  "))
        }
    }

    fn sync_theme(&mut self, ctx: &egui::Context) {
        if self.applied_theme != Some(self.ctrl.theme) {
            let egui_theme = match self.ctrl.theme {
                UiTheme::Dark => egui::Theme::Dark,
                UiTheme::Light => egui::Theme::Light,
            };
            ctx.set_theme(egui_theme);
            self.applied_theme = Some(self.ctrl.theme);
        }
    }

    fn sync_gpu_textures(&mut self, ctx: &egui::Context) {
        if self.uploaded_mesh_gen == self.ctrl.mesh_generation {
            return;
        }
        self.gpu_textures.clear();
        if let Some(mesh) = self.ctrl.document().mesh.as_ref() {
            let mesh_gen = self.ctrl.mesh_generation;
            for (idx, mat) in mesh.materials().iter().enumerate() {
                if let Some(tex) = mat.diffuse_texture.as_ref() {
                    let image = egui::ColorImage::from_rgba_unmultiplied(
                        [tex.width as usize, tex.height as usize],
                        &tex.rgba,
                    );
                    let handle = ctx.load_texture(
                        format!("foldcraft_mat_{mesh_gen}_{idx}"),
                        image,
                        egui::TextureOptions::LINEAR,
                    );
                    self.gpu_textures.push(Some(handle));
                } else {
                    self.gpu_textures.push(None);
                }
            }
        }
        self.uploaded_mesh_gen = self.ctrl.mesh_generation;
    }

    fn new_file_dialog(&self) -> rfd::FileDialog {
        let dialog = rfd::FileDialog::new();
        if let Some(dir) = self.ctrl.last_directory.as_deref()
            && dir.is_dir()
        {
            dialog.set_directory(dir)
        } else {
            dialog
        }
    }

    fn ensure_freecad_for_step(&mut self, path: &Path) -> bool {
        if !foldcraft_io::is_step_extension(path) || foldcraft_io::detect_freecad_cmd().is_some() {
            return true;
        }
        self.pick_freecad_cmd_dialog()
    }

    fn pick_freecad_cmd_dialog(&mut self) -> bool {
        let mut dialog =
            rfd::FileDialog::new().set_title("FreeCAD auswählen (freecadcmd.exe oder FreeCAD.exe)");
        if cfg!(windows) {
            dialog = dialog.add_filter("FreeCAD (freecadcmd.exe, FreeCAD.exe)", &["exe", "EXE"]);
        }
        let Some(picked) = dialog.pick_file() else {
            self.ctrl.status_message =
                "STEP-Import abgebrochen: freecadcmd.exe nicht ausgewählt.".to_string();
            return false;
        };
        match foldcraft_io::save_freecad_cmd_path(&picked) {
            Ok(resolved) => {
                self.ctrl.status_message = format!("FreeCAD gespeichert: {}", resolved.display());
                true
            }
            Err(err) => {
                self.ctrl.status_message = err.to_string();
                false
            }
        }
    }

    fn open_recent_file(&mut self, path: &Path) {
        if !self.ensure_freecad_for_step(path) {
            return;
        }
        if let Err(err) = self.ctrl.open_recent_file(path) {
            self.ctrl.status_message = err;
        } else {
            self.sync_draft_from_document();
        }
    }

    fn open_file_dialog(&mut self) {
        let picked = self
            .new_file_dialog()
            .set_title("3D-Modell oder Projekt öffnen")
            .add_filter(
                "3D-Modelle, CAD & Projekte (STEP, 3MF, OBJ, STL, glTF/GLB, FoldCraft)",
                &[
                    "step",
                    "stp",
                    "3mf",
                    "obj",
                    "stl",
                    "gltf",
                    "glb",
                    "foldcraft",
                    "STEP",
                    "STP",
                    "3MF",
                    "OBJ",
                    "STL",
                    "GLTF",
                    "GLB",
                    "FOLDCRAFT",
                ],
            )
            .pick_file();
        if let Some(path) = picked {
            self.queue_task(PendingTask::OpenFile(path));
        }
    }

    fn save_project_direct(&mut self) {
        match self.ctrl.save_current_project() {
            Ok(true) => {}
            Ok(false) => self.save_project_as_dialog(),
            Err(err) => self.ctrl.status_message = err,
        }
    }

    fn save_project_as_dialog(&mut self) {
        let default_name = self
            .ctrl
            .current_project_path
            .as_deref()
            .and_then(|p| p.file_name())
            .and_then(|s| s.to_str())
            .map_or_else(
                || format!("{}.foldcraft", self.ctrl.document().name.replace(' ', "_")),
                str::to_string,
            );
        let picked = self
            .new_file_dialog()
            .set_title("FoldCraft-Projekt speichern unter")
            .set_file_name(&default_name)
            .add_filter("FoldCraft-Projekt", &["foldcraft"])
            .save_file();
        if let Some(path) = picked
            && let Err(err) = self.ctrl.save_project_file(&path)
        {
            self.ctrl.status_message = err;
        }
    }

    fn render_recent_files_menu(&mut self, ui: &mut egui::Ui) {
        let recent: Vec<std::path::PathBuf> = self.ctrl.recent_files().to_vec();
        if recent.is_empty() {
            ui.add_enabled(false, egui::Button::new("Keine zuletzt verwendeten Dateien"));
            return;
        }
        for (idx, path) in recent.iter().enumerate() {
            let file_label = path
                .file_name()
                .and_then(|s| s.to_str())
                .map_or_else(|| path.display().to_string(), str::to_string);
            let label = format!("{}. {file_label}", idx + 1);
            if ui
                .button(label)
                .on_hover_text(path.display().to_string())
                .clicked()
            {
                ui.close();
                self.open_recent_file(path);
            }
        }
        ui.separator();
        if ui.button("Liste leeren").clicked() {
            self.ctrl.clear_recent_files();
            ui.close();
        }
    }

    fn export_svg_dialog(&mut self) {
        let default_name = format!("{}.svg", self.ctrl.document().name.replace(' ', "_"));
        let picked = self
            .new_file_dialog()
            .set_title("Schnittmuster als SVG exportieren")
            .set_file_name(&default_name)
            .add_filter("SVG Vektorgrafik", &["svg"])
            .save_file();
        if let Some(path) = picked
            && let Err(err) = self.ctrl.export_svg_file(&path)
        {
            self.ctrl.status_message = err;
        }
    }

    fn export_dxf_dialog(&mut self) {
        let default_name = format!("{}.dxf", self.ctrl.document().name.replace(' ', "_"));
        let picked = self
            .new_file_dialog()
            .set_title("Schnittmuster als DXF R12 exportieren (Plotter/CAD)")
            .set_file_name(&default_name)
            .add_filter("DXF CAD/Plotter", &["dxf"])
            .save_file();
        if let Some(path) = picked
            && let Err(err) = self.ctrl.export_dxf_file(&path)
        {
            self.ctrl.status_message = err;
        }
    }

    fn export_guide_pdf_dialog(&mut self) {
        let default_name = format!(
            "{}_anleitung.pdf",
            self.ctrl.document().name.replace(' ', "_")
        );
        let picked = self
            .new_file_dialog()
            .set_title("Bauanleitung als farbiges PDF exportieren (A4)")
            .set_file_name(&default_name)
            .add_filter("PDF-Bauanleitung", &["pdf"])
            .save_file();
        if let Some(path) = picked {
            self.queue_task(PendingTask::ExportGuidePdf(path));
        }
    }

    fn export_pdf_dialog(&mut self) {
        let trimmed = self.pdf_page_range_input.trim();
        self.ctrl.pdf_options.page_range = if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_string())
        };
        let default_name = format!("{}.pdf", self.ctrl.document().name.replace(' ', "_"));
        let picked = self
            .new_file_dialog()
            .set_title("Schnittmuster als mehrseitiges PDF exportieren (1:1 mm)")
            .set_file_name(&default_name)
            .add_filter("PDF-Dokument", &["pdf"])
            .save_file();
        if let Some(path) = picked {
            self.queue_task(PendingTask::ExportPdf(path));
        }
    }

    fn handle_shortcuts_and_drops(&mut self, ctx: &egui::Context) {
        // Drag-and-drop OBJ/STL/FoldCraft files onto the native window
        let dropped: Vec<_> = ctx.input(|i| i.raw.dropped_files.clone());
        for file in dropped {
            if let Err(err) = self.ctrl.open_mesh_file(file.path()) {
                self.ctrl.status_message = err;
            } else {
                self.sync_draft_from_document();
            }
        }

        // Standard Command/Ctrl shortcuts
        if ctx.input_mut(|i| i.consume_key(Modifiers::COMMAND, Key::O)) {
            self.open_file_dialog();
        }
        if ctx.input_mut(|i| i.consume_key(Modifiers::COMMAND.plus(Modifiers::SHIFT), Key::S)) {
            self.save_project_as_dialog();
        }
        if ctx.input_mut(|i| i.consume_key(Modifiers::COMMAND, Key::S)) {
            self.save_project_direct();
        }
        if ctx.input_mut(|i| i.consume_key(Modifiers::COMMAND, Key::E)) {
            self.export_svg_dialog();
        }
        if ctx.input_mut(|i| i.consume_key(Modifiers::COMMAND, Key::P)) {
            self.export_pdf_dialog();
        }
        if ctx.input_mut(|i| i.consume_key(Modifiers::COMMAND, Key::U)) {
            self.apply_pending_unfold();
        }
        if ctx.input_mut(|i| i.consume_key(Modifiers::COMMAND, Key::Z)) {
            self.ctrl.undo();
            self.sync_draft_from_document();
        }
        if ctx.input_mut(|i| i.consume_key(Modifiers::COMMAND, Key::Y)) {
            self.ctrl.redo();
            self.sync_draft_from_document();
        }

        // Single-key tool & island shortcuts (only when no text/number field has focus)
        if !ctx.egui_wants_keyboard_input() {
            if ctx.input_mut(|i| i.consume_key(Modifiers::NONE, Key::Num1)) {
                self.ctrl.set_tool(ToolMode::Navigate);
            }
            if ctx.input_mut(|i| i.consume_key(Modifiers::NONE, Key::Num2)) {
                self.ctrl.set_tool(ToolMode::CutJoin);
            }
            if ctx.input_mut(|i| i.consume_key(Modifiers::NONE, Key::Num3)) {
                self.ctrl.set_tool(ToolMode::MoveRotateIsland);
            }
            if ctx.input_mut(|i| i.consume_key(Modifiers::NONE, Key::Num4)) {
                self.ctrl.set_tool(ToolMode::EditFlaps);
            }
            if ctx.input_mut(|i| i.consume_key(Modifiers::NONE, Key::Num5)) {
                self.ctrl.set_tool(ToolMode::KnifeCut);
            }
            if ctx.input_mut(|i| i.consume_key(Modifiers::NONE, Key::Q)) {
                self.ctrl.rotate_selected_island_deg(-15.0);
            }
            if ctx.input_mut(|i| i.consume_key(Modifiers::NONE, Key::E)) {
                self.ctrl.rotate_selected_island_deg(15.0);
            }
            if !self.ctrl.interaction.selected_flap_edges.is_empty() {
                if ctx.input_mut(|i| {
                    i.consume_key(Modifiers::NONE, Key::Space)
                        || i.consume_key(Modifiers::NONE, Key::Enter)
                }) {
                    self.ctrl.apply_multi_flap_action(MultiFlapAction::SwapSide);
                }
                if ctx.input_mut(|i| {
                    i.consume_key(Modifiers::NONE, Key::Delete)
                        || i.consume_key(Modifiers::NONE, Key::Backspace)
                }) {
                    self.ctrl.apply_multi_flap_action(MultiFlapAction::TurnOff);
                }
            } else if self.ctrl.assembly_anim.active {
                if ctx.input_mut(|i| i.consume_key(Modifiers::NONE, Key::Space)) {
                    self.ctrl.assembly_toggle_play();
                }
                if ctx.input_mut(|i| i.consume_key(Modifiers::NONE, Key::ArrowLeft)) {
                    self.ctrl.assembly_step_prev();
                }
                if ctx.input_mut(|i| i.consume_key(Modifiers::NONE, Key::ArrowRight)) {
                    self.ctrl.assembly_step_next();
                }
            }
            if ctx.input_mut(|i| i.consume_key(Modifiers::NONE, Key::Escape)) {
                if self.ctrl.is_dragging_island() {
                    self.ctrl.cancel_island_drag();
                } else if self.ctrl.is_dragging_island_marquee() {
                    self.ctrl.cancel_island_marquee();
                } else if self.ctrl.is_dragging_flap_marquee() {
                    self.ctrl.cancel_flap_marquee();
                } else if self.ctrl.is_dragging_knife() {
                    self.ctrl.cancel_knife_cut();
                } else if !self.ctrl.interaction.selected_flap_edges.is_empty() {
                    self.ctrl.clear_flap_selection();
                } else if self.ctrl.interaction.tool != ToolMode::Navigate {
                    self.ctrl.set_tool(ToolMode::Navigate);
                } else {
                    self.ctrl.clear_selection();
                }
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    fn ui_top_bar(&mut self, ui: &mut egui::Ui) {
        // 1. Clean native-style Menu Bar
        ui.horizontal(|ui| {
            ui.menu_button("Datei", |ui| {
                if ui.button("Modell / Projekt öffnen… (Ctrl+O)").clicked() {
                    ui.close();
                    self.open_file_dialog();
                }
                let save_tooltip = self.ctrl.current_project_path.as_deref().map_or_else(
                    || "FoldCraft-Projekt speichern (Ctrl+S)".to_string(),
                    |p| format!("Direkt speichern in:\n{}", p.display()),
                );
                if ui
                    .button("Speichern (Ctrl+S)")
                    .on_hover_text(save_tooltip)
                    .clicked()
                {
                    ui.close();
                    self.save_project_direct();
                }
                if ui.button("Speichern unter… (Ctrl+Shift+S)").clicked() {
                    ui.close();
                    self.save_project_as_dialog();
                }
                ui.menu_button("Zuletzt verwendet", |ui| {
                    self.render_recent_files_menu(ui);
                });
                let autosave_tip = self.ctrl.autosave_path().map_or_else(
                    || "Automatische Sicherung vor großen Änderungen".to_string(),
                    |p| format!("Letzte automatische Sicherung laden:\n{}", p.display()),
                );
                if ui
                    .add_enabled(
                        self.ctrl.has_autosave(),
                        egui::Button::new("Autosave wiederherstellen"),
                    )
                    .on_hover_text(autosave_tip)
                    .clicked()
                {
                    ui.close();
                    if let Err(err) = self.ctrl.restore_autosave() {
                        self.ctrl.status_message = err;
                    } else {
                        self.sync_draft_from_document();
                    }
                }
                ui.menu_button("Beispielmodelle", |ui| {
                    for sample in SampleModel::ALL {
                        if ui.button(sample.label()).clicked() {
                            self.ctrl.load_sample(sample);
                            self.sync_draft_from_document();
                            ui.close();
                        }
                    }
                });
                ui.separator();
                if ui.button("Als PDF exportieren… (Ctrl+P)").clicked() {
                    ui.close();
                    self.export_pdf_dialog();
                }
                if ui.button("Als SVG exportieren… (Ctrl+E)").clicked() {
                    ui.close();
                    self.export_svg_dialog();
                }
                if ui.button("Als DXF exportieren… (Plotter/CAD)").clicked() {
                    ui.close();
                    self.export_dxf_dialog();
                }
                ui.separator();
                if ui.button("Beenden").clicked() {
                    ui.ctx().send_viewport_cmd(egui::ViewportCommand::Close);
                }
            });

            ui.menu_button("Bearbeiten", |ui| {
                if ui
                    .add_enabled(
                        self.ctrl.engine.can_undo(),
                        egui::Button::new("Rückgängig (Ctrl+Z)"),
                    )
                    .clicked()
                {
                    self.ctrl.undo();
                    self.sync_draft_from_document();
                    ui.close();
                }
                if ui
                    .add_enabled(
                        self.ctrl.engine.can_redo(),
                        egui::Button::new("Wiederholen (Ctrl+Y)"),
                    )
                    .clicked()
                {
                    self.ctrl.redo();
                    self.sync_draft_from_document();
                    ui.close();
                }
                ui.separator();
                if ui.button("Neu abwickeln (Ctrl+U)").clicked() {
                    self.apply_pending_unfold();
                    ui.close();
                }
                if ui.button("Manuelle Nähte zurücksetzen").clicked() {
                    self.ctrl.reset_seams();
                    ui.close();
                }
                if ui.button("Klebelaschen zurücksetzen").clicked() {
                    self.ctrl.reset_flaps();
                    ui.close();
                }
                if ui.button("Streifen waagerecht ausrichten").clicked() {
                    self.ctrl.align_islands();
                    ui.close();
                }
                if ui.button("Inseln neu anordnen (Auto-Pack)").clicked() {
                    self.ctrl.auto_pack_islands();
                    ui.close();
                }
                if ui
                    .add_enabled(
                        self.ctrl.oversized_island_count() > 0,
                        egui::Button::new("Übergroße Inseln automatisch teilen (Auto-Split)"),
                    )
                    .clicked()
                {
                    self.ctrl.auto_split_for_page(false);
                    ui.close();
                }
            });

            ui.menu_button("Werkzeuge", |ui| {
                let current_tool = self.ctrl.interaction.tool;
                for tool in ToolMode::ALL {
                    if ui
                        .selectable_label(current_tool == tool, tool.label())
                        .clicked()
                    {
                        self.ctrl.set_tool(tool);
                        ui.close();
                    }
                }
            });

            ui.menu_button("Ansicht", |ui| {
                if ui
                    .button(format!("Design wechseln → {}", self.ctrl.theme.toggle().label()))
                    .clicked()
                {
                    self.ctrl.theme = self.ctrl.theme.toggle();
                    ui.close();
                }
                ui.separator();
                if ui.button("3D-Kamera einpassen").clicked() {
                    self.ctrl.fit_3d_camera();
                    ui.close();
                }
                if ui.button("2D-Bogen einpassen").clicked() {
                    if let Some(vp2d) = self.last_vp_2d {
                        self.ctrl.fit_2d_camera(vp2d);
                    }
                    ui.close();
                }
                if ui.button("3D-Winkel zurücksetzen").clicked() {
                    self.ctrl.camera_3d.reset_angles();
                    self.ctrl.fit_3d_camera();
                    ui.close();
                }
                ui.separator();
                ui.checkbox(&mut self.show_inspector, "Seitenleiste anzeigen");
                let mut show_tex = self.ctrl.view_3d.show_textures && self.ctrl.view_2d.show_textures;
                if ui.checkbox(&mut show_tex, "Texturen anzeigen (3D & 2D)").changed() {
                    self.ctrl.view_3d.show_textures = show_tex;
                    self.ctrl.view_2d.show_textures = show_tex;
                    self.ctrl.pdf_options.show_textures = show_tex;
                }
                ui.checkbox(&mut self.ctrl.view_3d.show_dimensions, "3D Bemaßung (mm)");
                ui.checkbox(
                    &mut self.ctrl.view_3d.show_fold_colors,
                    "3D Trennlinien (verbundene Kacheln)",
                );
                ui.checkbox(&mut self.ctrl.view_3d.show_wireframe, "3D Drahtgitter");
                ui.checkbox(
                    &mut self.ctrl.view_3d.show_quad_diagonals,
                    "3D Quad-Diagonalen",
                );
                ui.checkbox(&mut self.ctrl.view_3d.highlight_cut_seams, "3D Schnittkanten");
                ui.checkbox(&mut self.ctrl.view_2d.show_page_grid, "2D Seitenraster");
                ui.checkbox(&mut self.ctrl.view_2d.show_flaps, "Klebelaschen anzeigen");
                ui.checkbox(&mut self.ctrl.view_2d.show_edge_ids, "Kanten-Nummern (IDs)");
                ui.checkbox(&mut self.ctrl.view_2d.show_flat_edges, "Flache Faltlinien");
            });

            ui.menu_button("Hilfe", |ui| {
                if ui.button("Tastenkürzel & Bedienung…").clicked() {
                    self.show_shortcuts_window = true;
                    ui.close();
                }
            });

            let is_dirty = self.ctrl.is_dirty();
            let dirty_suffix = if is_dirty { " *" } else { "" };
            if let Some(proj_path) = self.ctrl.current_project_path.as_deref() {
                let file_name = proj_path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .map_or_else(|| proj_path.display().to_string(), str::to_string);
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let text = format!("Projekt: {file_name}{dirty_suffix}");
                    let label = if is_dirty {
                        egui::RichText::new(text).color(Color32::from_rgb(235, 165, 65))
                    } else {
                        egui::RichText::new(text).weak()
                    };
                    ui.label(label)
                        .on_hover_text(proj_path.display().to_string());
                });
            } else if is_dirty {
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.colored_label(
                        Color32::from_rgb(235, 165, 65),
                        "Ungespeicherte Änderungen *",
                    );
                });
            }
        });

        ui.separator();

        // 2. Single-row Icon Toolbar (File | Tools | Core Actions | Utilities)
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 4.0;

            // File actions
            if icon_button(
                ui,
                Icon::Open,
                Some("Öffnen"),
                true,
                "3D-Modell (.obj/.stl) oder .foldcraft-Projekt öffnen (Ctrl+O)",
            )
            .clicked()
            {
                self.open_file_dialog();
            }

            let is_dirty = self.ctrl.is_dirty();
            let save_label = if is_dirty { "Speichern *" } else { "Speichern" };
            let save_accent = is_dirty.then_some(Color32::from_rgb(46, 130, 196));
            let save_tooltip = self.ctrl.current_project_path.as_deref().map_or_else(
                || "Projekt speichern (Ctrl+S)".to_string(),
                |p| format!("Direkt speichern in:\n{} (Ctrl+S)", p.display()),
            );
            if icon_accent_button(ui, Icon::Save, save_label, save_accent, &save_tooltip).clicked()
            {
                self.save_project_direct();
            }

            ui.menu_button("Zuletzt ▾", |ui| {
                self.render_recent_files_menu(ui);
            });

            ui.menu_button("Export ▾", |ui| {
                if ui.button("Als PDF exportieren… (Ctrl+P)").clicked() {
                    ui.close();
                    self.export_pdf_dialog();
                }
                if ui.button("Als SVG exportieren… (Ctrl+E)").clicked() {
                    ui.close();
                    self.export_svg_dialog();
                }
                if ui.button("Als DXF exportieren… (Plotter/CAD)").clicked() {
                    ui.close();
                    self.export_dxf_dialog();
                }
            });

            ui.separator();

            // Tool selector with crisp vector icons
            let active_tool = self.ctrl.interaction.tool;
            for (tool, icon, short_label) in [
                (ToolMode::Navigate, Icon::Navigate, "Navigieren"),
                (ToolMode::CutJoin, Icon::CutJoin, "Cut/Join"),
                (ToolMode::MoveRotateIsland, Icon::MoveIsland, "Insel"),
                (ToolMode::EditFlaps, Icon::EditFlaps, "Laschen"),
                (ToolMode::KnifeCut, Icon::Knife, "Messer"),
            ] {
                if icon_selectable(ui, icon, short_label, active_tool == tool, tool.hint())
                    .clicked()
                {
                    self.ctrl.set_tool(tool);
                }
            }

            ui.separator();

            // Undo / Redo / Auto-Pack / Re-Unfold
            if icon_button(
                ui,
                Icon::Undo,
                None,
                self.ctrl.engine.can_undo(),
                "Rückgängig (Ctrl+Z)",
            )
            .clicked()
            {
                self.ctrl.undo();
                self.sync_draft_from_document();
            }
            if icon_button(
                ui,
                Icon::Redo,
                None,
                self.ctrl.engine.can_redo(),
                "Wiederholen (Ctrl+Y)",
            )
            .clicked()
            {
                self.ctrl.redo();
                self.sync_draft_from_document();
            }
            if icon_button(
                ui,
                Icon::AutoPack,
                Some("Pack"),
                true,
                "Inseln automatisch neu auf dem Bogen anordnen (Auto-Pack)",
            )
            .clicked()
            {
                self.ctrl.auto_pack_islands();
            }

            let pending = self.has_pending_unfold();
            let reunfold_label = if pending {
                "Abwickeln *"
            } else {
                "Abwickeln"
            };
            let accent = pending.then_some(Color32::from_rgb(205, 115, 30));
            if icon_accent_button(
                ui,
                Icon::Reunfold,
                reunfold_label,
                accent,
                "Abwicklung mit aktuellen Parametern neu starten (Ctrl+U)",
            )
            .clicked()
            {
                self.apply_pending_unfold();
            }

            let guide_active = self.ctrl.assembly_anim.active;
            let guide_accent = guide_active.then_some(Color32::from_rgb(24, 152, 128));
            if icon_accent_button(
                ui,
                Icon::TabUnfold,
                "Anleitung 3D",
                guide_accent,
                "Interaktive 3D-Bauanleitung (Schritt-Modus + Einflug-Animation) ein-/ausschalten",
            )
            .clicked()
            {
                self.ctrl.toggle_assembly_mode();
            }

            // Right-aligned global view toggles
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                if icon_button(
                    ui,
                    Icon::Sidebar,
                    None,
                    true,
                    "Seitenleiste ein-/ausblenden",
                )
                .clicked()
                {
                    self.show_inspector = !self.show_inspector;
                }
                let (theme_icon, theme_tip) = match self.ctrl.theme {
                    UiTheme::Dark => (Icon::Sun, "Auf helles Design wechseln"),
                    UiTheme::Light => (Icon::Moon, "Auf dunkles Design wechseln"),
                };
                if icon_button(ui, theme_icon, None, true, theme_tip).clicked() {
                    self.ctrl.theme = self.ctrl.theme.toggle();
                }
            });
        });
    }

    fn ui_viewport_3d_header(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            ui.strong("3D");
            ui.separator();

            ui.spacing_mut().slider_width = 64.0;
            ui.weak("Transp.");
            let mut transparency_pct = (1.0 - self.ctrl.view_3d.opacity).clamp(0.0, 1.0) * 100.0;
            if ui
                .add(
                    egui::Slider::new(&mut transparency_pct, 0.0..=100.0)
                        .suffix("%")
                        .max_decimals(0),
                )
                .on_hover_text(
                    "Transparenz des 3D-Modells bzw. der grauen fertigen Teile in der 3D-Anleitung (0% = deckend, 100% = durchsichtig)",
                )
                .changed()
            {
                self.ctrl.view_3d.opacity = (1.0 - transparency_pct / 100.0).clamp(0.0, 1.0);
            }

            ui.weak("Spalt");
            let mut gap_pct = self.ctrl.view_3d.seam_gap.clamp(0.0, 1.0) * 100.0;
            if ui
                .add(
                    egui::Slider::new(&mut gap_pct, 0.0..=100.0)
                        .suffix("%")
                        .max_decimals(0),
                )
                .on_hover_text("Abstand zwischen nicht zusammenhängenden Kacheln im 3D-Modell")
                .changed()
            {
                self.ctrl.view_3d.seam_gap = (gap_pct / 100.0).clamp(0.0, 1.0);
            }

            ui.checkbox(&mut self.ctrl.view_3d.show_dimensions, "Maße")
                .on_hover_text("3D-Bemaßungsbox in Millimetern anzeigen");
            ui.checkbox(&mut self.ctrl.view_3d.show_textures, "Textur")
                .on_hover_text("3D-Texturen ein-/ausblenden");

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if icon_button(ui, Icon::FitView, None, true, "3D-Kamera einpassen").clicked() {
                    self.ctrl.fit_3d_camera();
                }
            });
        });
    }

    fn ui_viewport_2d_header(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            ui.strong("2D");
            ui.weak(format!(
                "{}×{} S. · {:.0}%",
                self.last_page_cols,
                self.last_page_rows,
                self.ctrl.camera_2d.pixels_per_mm * 26.458
            ));
            ui.separator();

            ui.checkbox(&mut self.ctrl.view_2d.show_flaps, "Laschen")
                .on_hover_text("Klebelaschen im 2D-Schnittbogen anzeigen");
            ui.checkbox(&mut self.ctrl.view_2d.show_edge_ids, "IDs")
                .on_hover_text("Kanten-Nummern (Paar-IDs) anzeigen");

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                if icon_button(ui, Icon::FitView, None, true, "2D-Bogen einpassen").clicked()
                    && let Some(vp2d) = self.last_vp_2d
                {
                    self.ctrl.fit_2d_camera(vp2d);
                }

                let oversized_count = self.ctrl.oversized_island_count();
                if oversized_count > 0 {
                    let msg = format!("{oversized_count} zu groß · Auto-Split");
                    if icon_accent_button(
                        ui,
                        Icon::Knife,
                        &msg,
                        Some(Color32::from_rgb(175, 58, 70)),
                        "Übergroße Inseln automatisch so teilen, dass alle auf eine Druckseite passen",
                    )
                    .clicked()
                    {
                        self.ctrl.auto_split_for_page(false);
                    }
                }

                if self.last_overlap_count > 0 {
                    let msg = format!("{} Überlappung(en)", self.last_overlap_count);
                    if icon_accent_button(
                        ui,
                        Icon::Warning,
                        &msg,
                        Some(Color32::from_rgb(195, 65, 50)),
                        "Klicken um Überlappungen automatisch zu beheben (Auto-Pack)",
                    )
                    .clicked()
                    {
                        self.ctrl.auto_pack_islands();
                    }
                } else if self.last_margin_warn_count > 0 {
                    let msg = format!("{} am Rand", self.last_margin_warn_count);
                    if icon_accent_button(
                        ui,
                        Icon::Warning,
                        &msg,
                        Some(Color32::from_rgb(185, 120, 30)),
                        "Klicken um Inseln sauber innerhalb der Druckränder anzuordnen (Auto-Pack)",
                    )
                    .clicked()
                    {
                        self.ctrl.auto_pack_islands();
                    }
                }
            });
        });
    }

    /// Calm, stationary context bar under the 2D viewport for selected island or multi-selected flaps.
    fn ui_viewport_2d_context_bar(&mut self, ui: &mut egui::Ui) {
        let sel_flap_count = self.ctrl.interaction.selected_flap_edges.len();
        if sel_flap_count > 0 {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                ui.strong(format!("{sel_flap_count} Lasche(n)"));
                ui.separator();
                if icon_button(
                    ui,
                    Icon::Swap,
                    Some("Seite wechseln"),
                    true,
                    "Ausgewählte Klebelaschen auf die Partner-Insel wechseln (Space)",
                )
                .clicked()
                {
                    self.ctrl.apply_multi_flap_action(MultiFlapAction::SwapSide);
                }
                if ui.button("Zyklus").clicked() {
                    self.ctrl.apply_multi_flap_action(MultiFlapAction::Cycle);
                }
                if ui.button("Alle aus").clicked() {
                    self.ctrl.apply_multi_flap_action(MultiFlapAction::TurnOff);
                }
                if ui.button("Auto").clicked() {
                    self.ctrl.apply_multi_flap_action(MultiFlapAction::ResetAuto);
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if icon_button(ui, Icon::Close, None, true, "Laschen-Auswahl aufheben (Esc)")
                        .clicked()
                    {
                        self.ctrl.clear_flap_selection();
                    }
                });
            });
            return;
        }

        let selected_islands = self.ctrl.interaction.all_selected_islands();
        if !selected_islands.is_empty() {
            let is_multi = selected_islands.len() > 1;
            let primary_id = self
                .ctrl
                .interaction
                .selected_island
                .unwrap_or(selected_islands[0]);
            let rot_deg = self
                .ctrl
                .document()
                .pattern
                .as_ref()
                .and_then(|p| p.islands.iter().find(|i| i.id == primary_id))
                .map_or(0.0, |i| i.transform.rotation_rad.to_degrees());
            let oversized = !is_multi && self.ctrl.is_island_oversized_for_page(primary_id);

            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                if is_multi {
                    ui.strong(format!("{} Inseln", selected_islands.len()));
                } else {
                    ui.strong(format!("Insel #{}", primary_id + 1));
                    ui.weak(format!("{rot_deg:.0}°"));
                }
                if oversized {
                    ui.colored_label(
                        to_color32(palette::OVERLAP_WARNING),
                        "Größer als Seite",
                    )
                    .on_hover_text(
                        "Diese Fläche ist größer als der druckbare Seitenbereich — mit 'Teilen' oder dem Messer-Werkzeug (5) zuschneiden",
                    );
                }
                if !is_multi {
                    ui.separator();
                    if oversized
                        && icon_accent_button(
                            ui,
                            Icon::Knife,
                            "Auto-Split",
                            Some(Color32::from_rgb(175, 58, 70)),
                            "Teilt diese übergroße Insel automatisch, bis alle Hälften auf eine Druckseite passen",
                        )
                        .clicked()
                    {
                        self.ctrl.auto_split_for_page(true);
                    }
                    if icon_button(
                        ui,
                        Icon::Knife,
                        Some("│ Teilen"),
                        true,
                        "Ausgewählte Insel senkrecht durch die Mitte schneiden (inkl. neuer Klebelaschen)",
                    )
                    .clicked()
                    {
                        self.ctrl.split_selected_island_bisect(true);
                    }
                    if ui
                        .button("─ Teilen")
                        .on_hover_text(
                            "Ausgewählte Insel waagerecht durch die Mitte schneiden (inkl. neuer Klebelaschen)",
                        )
                        .clicked()
                    {
                        self.ctrl.split_selected_island_bisect(false);
                    }
                }
                ui.separator();
                if icon_button(ui, Icon::RotateLeft, Some("-90°"), true, "Um 90° links drehen")
                    .clicked()
                {
                    self.ctrl.rotate_selected_island_deg(-90.0);
                }
                if ui.button("-15°").on_hover_text("Um 15° links drehen (Q)").clicked() {
                    self.ctrl.rotate_selected_island_deg(-15.0);
                }
                if ui.button("+15°").on_hover_text("Um 15° rechts drehen (E)").clicked() {
                    self.ctrl.rotate_selected_island_deg(15.0);
                }
                if icon_button(
                    ui,
                    Icon::RotateRight,
                    Some("+90°"),
                    true,
                    "Um 90° rechts drehen",
                )
                .clicked()
                {
                    self.ctrl.rotate_selected_island_deg(90.0);
                }
                if ui
                    .button("═ Kante")
                    .on_hover_text(
                        "Dreht die Insel(n) so, dass die längste Außenkante exakt waagerecht liegt",
                    )
                    .clicked()
                {
                    self.ctrl.align_selected_island_to_longest_edge();
                }

                if is_multi {
                    ui.separator();
                    ui.weak("Ausrichten:");
                    for (label, mode, tip) in [
                        ("Links", IslandAlignMode::Left, "Am linken Rand ausrichten"),
                        ("Mitte X", IslandAlignMode::CenterX, "Horizontal zentrieren"),
                        ("Rechts", IslandAlignMode::Right, "Am rechten Rand ausrichten"),
                        ("Oben", IslandAlignMode::Top, "Am oberen Rand ausrichten"),
                        ("Mitte Y", IslandAlignMode::CenterY, "Vertikal zentrieren"),
                        ("Unten", IslandAlignMode::Bottom, "Am unteren Rand ausrichten"),
                    ] {
                        if ui.button(label).on_hover_text(tip).clicked() {
                            self.ctrl.align_selected_islands(mode);
                        }
                    }
                    if selected_islands.len() >= 3 {
                        if ui
                            .button("↔ Verteilen")
                            .on_hover_text("Horizontal gleichmäßig verteilen")
                            .clicked()
                        {
                            self.ctrl
                                .align_selected_islands(IslandAlignMode::DistributeH);
                        }
                        if ui
                            .button("↕ Verteilen")
                            .on_hover_text("Vertikal gleichmäßig verteilen")
                            .clicked()
                        {
                            self.ctrl
                                .align_selected_islands(IslandAlignMode::DistributeV);
                        }
                    }
                }

                ui.separator();
                ui.weak("Laschen:");
                for (label, action) in [
                    ("An", IslandFlapAction::AllOn),
                    ("Aus", IslandFlapAction::AllOff),
                    ("Umkehren", IslandFlapAction::FlipAll),
                    ("Oben", IslandFlapAction::OnlyTop),
                    ("Unten", IslandFlapAction::OnlyBottom),
                    ("Links", IslandFlapAction::OnlyLeft),
                    ("Rechts", IslandFlapAction::OnlyRight),
                ] {
                    if ui.button(label).clicked() {
                        if is_multi {
                            self.ctrl.apply_selected_islands_flaps(action);
                        } else {
                            self.ctrl.apply_island_flaps(primary_id, action);
                        }
                    }
                }

                ui.separator();
                if icon_button(ui, Icon::Close, None, true, "Insel-Auswahl aufheben (Esc)")
                    .clicked()
                {
                    self.ctrl.clear_selection();
                }
            });
        }
    }

    fn ui_inspector_tabs(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 2.0;
            let tab_w = ((ui.available_width() - 4.0) / 3.0).max(60.0);
            if icon_tab(
                ui,
                Icon::TabUnfold,
                "Abwicklung",
                self.sidebar_tab == SidebarTab::Unfold,
                tab_w,
            )
            .clicked()
            {
                self.sidebar_tab = SidebarTab::Unfold;
            }
            if icon_tab(
                ui,
                Icon::TabView,
                "Ansicht",
                self.sidebar_tab == SidebarTab::View,
                tab_w,
            )
            .clicked()
            {
                self.sidebar_tab = SidebarTab::View;
            }
            if icon_tab(
                ui,
                Icon::TabPrint,
                "Druck",
                self.sidebar_tab == SidebarTab::PrintInfo,
                tab_w,
            )
            .clicked()
            {
                self.sidebar_tab = SidebarTab::PrintInfo;
            }
        });
    }

    fn ui_inspector_body(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical()
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.add_space(4.0);
                match self.sidebar_tab {
                    SidebarTab::Unfold => self.ui_tab_unfold(ui),
                    SidebarTab::View => self.ui_tab_view(ui),
                    SidebarTab::PrintInfo => self.ui_tab_print_info(ui),
                }
                ui.add_space(8.0);
            });
    }

    #[allow(clippy::too_many_lines)]
    fn ui_tab_unfold(&mut self, ui: &mut egui::Ui) {
        // Card 1: Scale / Physical Dimensions
        section_card(ui, "Modellgröße (Maßstab)", |ui| {
            egui::Grid::new("grid_scale")
                .num_columns(2)
                .spacing([8.0, 6.0])
                .show(ui, |ui| {
                    ui.label("Achse");
                    let current_axis = self.ctrl.scale_axis;
                    egui::ComboBox::from_id_salt("scale_axis_combo")
                        .width(120.0)
                        .selected_text(current_axis.label())
                        .show_ui(ui, |ui| {
                            for axis in ScaleAxis::ALL {
                                if ui
                                    .selectable_label(current_axis == axis, axis.label())
                                    .clicked()
                                {
                                    self.ctrl.scale_axis = axis;
                                }
                            }
                        });
                    ui.end_row();

                    ui.label("Zielmaß");
                    ui.horizontal(|ui| {
                        ui.add(
                            egui::DragValue::new(&mut self.ctrl.target_height_mm)
                                .range(5.0..=2000.0)
                                .speed(1.0)
                                .suffix(" mm")
                                .max_decimals(1),
                        );
                        if ui
                            .add_enabled(!self.is_busy(), egui::Button::new("Skalieren"))
                            .clicked()
                        {
                            let axis = self.ctrl.scale_axis;
                            let dim = self.ctrl.target_height_mm;
                            self.queue_task(PendingTask::Scale {
                                axis,
                                target_mm: dim,
                            });
                        }
                    });
                    ui.end_row();
                });
        });

        ui.add_space(6.0);

        // Card 2: Strip & Unfold Assistant
        section_card(ui, "Streifen & Abwicklung", |ui| {
            let presets = self.ctrl.unfold_presets();
            let current_draft_preset = self.draft_as_preset("");
            let matched_preset_name: Option<String> = presets
                .iter()
                .find(|p| {
                    let mut tmp = self.ctrl.document().config;
                    current_draft_preset.apply_to(&mut tmp);
                    p.matches_config(&tmp)
                })
                .map(|p| p.name.clone());
            let selected_is_custom = matched_preset_name
                .as_deref()
                .and_then(|n| presets.iter().find(|p| p.name == n))
                .is_some_and(|p| !p.builtin);

            let mut trigger_auto = false;
            ui.horizontal(|ui| {
                ui.label("Preset");
                let combo_label = matched_preset_name
                    .as_deref()
                    .unwrap_or("Benutzerdefiniert");
                egui::ComboBox::from_id_salt("unfold_preset_combo")
                    .width(154.0)
                    .selected_text(combo_label)
                    .show_ui(ui, |ui| {
                        let mut saw_custom = false;
                        for preset in &presets {
                            if !preset.builtin && !saw_custom {
                                ui.separator();
                                saw_custom = true;
                            }
                            let is_sel =
                                matched_preset_name.as_deref() == Some(preset.name.as_str());
                            let label = if preset.builtin {
                                preset.name.clone()
                            } else {
                                format!("★ {}", preset.name)
                            };
                            if ui.selectable_label(is_sel, label).clicked() {
                                self.load_preset_into_draft(preset);
                                trigger_auto = true;
                            }
                        }
                    });
            });

            ui.horizontal(|ui| {
                ui.add(
                    egui::TextEdit::singleline(&mut self.preset_name_input)
                        .desired_width(116.0)
                        .hint_text("Preset-Name…"),
                );
                if ui
                    .button("Speichern")
                    .on_hover_text("Aktuelle Abwicklungsparameter als eigenes Preset speichern")
                    .clicked()
                {
                    let preset = self.draft_as_preset(&self.preset_name_input);
                    match self.ctrl.save_custom_unfold_preset(preset.clone()) {
                        Ok(()) => {
                            self.selected_preset_name = Some(preset.name.trim().to_string());
                        }
                        Err(err) => {
                            self.ctrl.status_message = err;
                        }
                    }
                }
                if selected_is_custom
                    && let Some(del_name) = matched_preset_name.clone()
                    && ui
                        .button("×")
                        .on_hover_text("Ausgewähltes eigenes Preset löschen")
                        .clicked()
                {
                    self.ctrl.delete_custom_unfold_preset(&del_name);
                    if self.selected_preset_name.as_deref() == Some(del_name.as_str()) {
                        self.selected_preset_name = None;
                    }
                }
            });

            ui.add_space(4.0);
            if ui
                .add_enabled(
                    !self.is_busy(),
                    egui::Button::new("⚡ Streifen + Einseitige Laschen"),
                )
                .on_hover_text(
                    "Schaltet auf Streifen-Abwicklung + automatische Ausrichtung + einseitige Laschen (Oben)",
                )
                .clicked()
            {
                self.queue_task(PendingTask::StripOneSidePreset);
            }

            ui.add_space(6.0);
            egui::Grid::new("grid_unfold")
                .num_columns(2)
                .spacing([8.0, 6.0])
                .show(ui, |ui| {
                    ui.label("Modus");
                    egui::ComboBox::from_id_salt("unfold_strategy_combo")
                        .width(142.0)
                        .selected_text(self.strategy_draft.label())
                        .show_ui(ui, |ui| {
                            for strategy in UnfoldStrategy::ALL {
                                if ui
                                    .selectable_label(
                                        self.strategy_draft == strategy,
                                        strategy.label(),
                                    )
                                    .clicked()
                                {
                                    self.strategy_draft = strategy;
                                    trigger_auto = true;
                                }
                            }
                        });
                    ui.end_row();

                    ui.label("Laschen-Seite");
                    egui::ComboBox::from_id_salt("flap_side_rule_combo")
                        .width(142.0)
                        .selected_text(self.side_rule_draft.label())
                        .show_ui(ui, |ui| {
                            for rule in FlapSideRule::ALL {
                                if ui
                                    .selectable_label(self.side_rule_draft == rule, rule.label())
                                    .clicked()
                                {
                                    self.side_rule_draft = rule;
                                    trigger_auto = true;
                                }
                            }
                        });
                    ui.end_row();

                    ui.label("Max. Knick");
                    let resp = ui
                        .add(
                            egui::DragValue::new(&mut self.max_bend_draft)
                                .range(0.0..=90.0)
                                .speed(1.0)
                                .suffix("°")
                                .max_decimals(0),
                        )
                        .on_hover_text(
                            "Maximal erlaubter Knickwinkel im Streifen (kleiner = gerader, Standard 25°)",
                        );
                    if resp.drag_stopped() || resp.lost_focus() {
                        trigger_auto = true;
                    }
                    ui.end_row();

                    ui.label("Min. Breite");
                    let resp = ui
                        .add(
                            egui::DragValue::new(&mut self.min_width_draft)
                                .range(0.0..=40.0)
                                .speed(0.5)
                                .suffix(" mm")
                                .max_decimals(0),
                        )
                        .on_hover_text(
                            "Fügt schmalere parallele Streifen automatisch seitlich zusammen (0 mm = aus, Standard 8 mm)",
                        );
                    if resp.drag_stopped() || resp.lost_focus() {
                        trigger_auto = true;
                    }
                    ui.end_row();

                    ui.label("Flach-Winkel");
                    let resp = ui
                        .add(
                            egui::DragValue::new(&mut self.flat_angle_draft)
                                .range(0.5..=40.0)
                                .speed(0.5)
                                .suffix("°")
                                .max_decimals(1),
                        )
                        .on_hover_text(
                            "Führt fast-ebene Dreiecke & leicht verwundene Quads unter diesem Knickwinkel als gemeinsame ebene Fläche / Quad zusammen (Standard 1°)",
                        );
                    if resp.drag_stopped() || resp.lost_focus() {
                        trigger_auto = true;
                    }
                    ui.end_row();

                    ui.label("Mini-Inseln bis");
                    let resp = ui
                        .add(
                            egui::DragValue::new(&mut self.small_island_mm_draft)
                                .range(0.0..=100.0)
                                .speed(1.0)
                                .suffix(" mm")
                                .max_decimals(0),
                        )
                        .on_hover_text(
                            "Hängt kleine Restinseln bis zu dieser Kantenlänge automatisch überlappungsfrei an Nachbarinseln an (0 mm = aus, Standard 25 mm)",
                        );
                    if resp.drag_stopped() || resp.lost_focus() {
                        trigger_auto = true;
                    }
                    ui.end_row();

                    ui.label("Max. Zellen");
                    let resp = ui
                        .add(
                            egui::DragValue::new(&mut self.small_island_cells_draft)
                                .range(0..=64)
                                .speed(0.5),
                        )
                        .on_hover_text(
                            "Maximale Anzahl Quads/Dreiecke für automatische Mini-Insel-Zusammenführung (0 = aus, Standard 12)",
                        );
                    if resp.drag_stopped() || resp.lost_focus() {
                        trigger_auto = true;
                    }
                    ui.end_row();

                    ui.label("Papierdicke");
                    ui.horizontal(|ui| {
                        let resp = ui
                            .add(
                                egui::DragValue::new(&mut self.paper_thickness_draft)
                                    .range(0.05..=2.0)
                                    .speed(0.02)
                                    .suffix(" mm")
                                    .max_decimals(2),
                            )
                            .on_hover_text(
                                "Physikalische Papier-/Kartonstärke (korrigiert Wickelröhren-Umfang auf neutraler Faser & dient als Basis für Lochspiel)",
                            );
                        if resp.drag_stopped() || resp.lost_focus() {
                            trigger_auto = true;
                        }
                        for (lbl, t_mm) in [("160g", 0.20), ("200g", 0.25), ("300g", 0.38)] {
                            let active = (self.paper_thickness_draft - t_mm).abs() < 0.015;
                            if ui.selectable_label(active, lbl).clicked() {
                                self.paper_thickness_draft = t_mm;
                                trigger_auto = true;
                            }
                        }
                    });
                    ui.end_row();

                    ui.label("Lochspiel");
                    ui.horizontal(|ui| {
                        let resp = ui
                            .add(
                                egui::DragValue::new(&mut self.cutout_clearance_draft)
                                    .range(0.0..=2.0)
                                    .speed(0.05)
                                    .suffix(" mm")
                                    .max_decimals(2),
                            )
                            .on_hover_text(
                                "Weitet erkannte Achslöcher & Schlitze pro Seite auf (z. B. +0.30 mm Spiel gegen Klemmen durch Kartonstärke)",
                            );
                        if resp.drag_stopped() || resp.lost_focus() {
                            trigger_auto = true;
                        }
                        if ui
                            .small_button("Auto")
                            .on_hover_text("Setzt Lochspiel auf Papierdicke + 0.10 mm")
                            .clicked()
                        {
                            self.cutout_clearance_draft =
                                ((self.paper_thickness_draft + 0.10) * 20.0).round() / 20.0;
                            trigger_auto = true;
                        }
                    });
                    ui.end_row();
                });

            ui.add_space(4.0);
            ui.horizontal(|ui| {
                if ui
                    .checkbox(&mut self.auto_align_draft, "Auto-Ausrichten")
                    .changed()
                {
                    trigger_auto = true;
                }
                if ui.button("Ausrichten").clicked() {
                    self.ctrl.align_islands();
                }
            });
            if ui
                .checkbox(
                    &mut self.separate_backing_draft,
                    "Karton-Teile auf eigene Druckseite",
                )
                .on_hover_text(
                    "Packt Teile mit Karton-Träger (K1.0/K1.5/K2.0) auf separate A4-Seiten zum vollflächigen Aufkleben auf Graupappe",
                )
                .changed()
            {
                trigger_auto = true;
            }
            if ui
                .checkbox(
                    &mut self.group_identical_draft,
                    "Gleiche Teile gruppieren (×2, ×4)",
                )
                .on_hover_text(
                    "Fasst identische Bauteile (z. B. 4 Trägerwände, 2 Stellringe) zu einem Schnittteil mit ×N-Badge zusammen",
                )
                .changed()
            {
                trigger_auto = true;
            }

            let has_pending = self.has_pending_unfold();
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                let btn_label = if has_pending {
                    "Neu abwickeln *"
                } else {
                    "Neu abwickeln"
                };
                let accent = has_pending.then_some(Color32::from_rgb(205, 115, 30));
                let clicked = icon_accent_button(
                    ui,
                    Icon::Reunfold,
                    btn_label,
                    accent,
                    "Startet die Abwicklung mit den eingestellten Parametern neu (Ctrl+U)",
                )
                .clicked();
                ui.checkbox(&mut self.auto_reunfold, "Sofort")
                    .on_hover_text("Nach jeder Parameter-Änderung automatisch neu abwickeln");
                if clicked || (self.auto_reunfold && trigger_auto && has_pending) {
                    self.apply_pending_unfold();
                }
            });
            if has_pending && !self.auto_reunfold {
                ui.colored_label(
                    Color32::from_rgb(220, 155, 65),
                    "Geändert — 'Neu abwickeln' zum Übernehmen.",
                );
            }
        });

        ui.add_space(6.0);

        // Card 3: Global Glue Flap Settings
        section_card(ui, "Klebelaschen (Global)", |ui| {
            let mut changed = false;
            if ui
                .checkbox(&mut self.flap_draft.enabled, "Klebelaschen aktiv")
                .changed()
            {
                changed = true;
            }
            if ui
                .checkbox(
                    &mut self.flap_draft.auto_contact_flaps,
                    "Kontakt-Laschen (CAD-Gehäuse)",
                )
                .on_hover_text(
                    "Erzeugt automatisch 90°-Klebelaschen an rechtwinkligen Kontaktkanten zwischen getrennten CAD-Platten (z. B. Gehäusewände)",
                )
                .changed()
            {
                changed = true;
            }
            if ui
                .checkbox(
                    &mut self.flap_draft.avoid_cardboard_flaps,
                    "Karton-Laschen vermeiden",
                )
                .on_hover_text(
                    "Verschiebt Klebelaschen bei Karton-Teilen (K1.0/K1.5/K2.0) automatisch auf den Papier-Partner und markiert Karton-an-Karton-Stöße als Klebekante (Stop-Linie)",
                )
                .changed()
            {
                changed = true;
            }
            if ui
                .checkbox(
                    &mut self.flap_draft.dynamic_height,
                    "Dynamische Höhe (ans Teil)",
                )
                .on_hover_text(
                    "Passt die Höhe jeder Klebelasche automatisch an Kantenlänge, Bauteil- und Partner-Tiefe an",
                )
                .changed()
            {
                changed = true;
            }
            if ui
                .checkbox(&mut self.flap_draft.color_flaps, "Klebelaschen einfärben")
                .changed()
            {
                changed = true;
            }

            ui.add_space(4.0);
            egui::Grid::new("grid_flaps")
                .num_columns(2)
                .spacing([8.0, 6.0])
                .show(ui, |ui| {
                    ui.label("Form");
                    egui::ComboBox::from_id_salt("flap_style_combo")
                        .width(136.0)
                        .selected_text(self.flap_draft.style.label())
                        .show_ui(ui, |ui| {
                            for style in FlapStyle::ALL {
                                if ui
                                    .selectable_label(self.flap_draft.style == style, style.label())
                                    .clicked()
                                {
                                    self.flap_draft.style = style;
                                    changed = true;
                                }
                            }
                        });
                    ui.end_row();

                    ui.label(if self.flap_draft.dynamic_height {
                        "Max. Höhe"
                    } else {
                        "Höhe"
                    });
                    let h_resp = ui.add(
                        egui::DragValue::new(&mut self.flap_draft.width_mm)
                            .range(1.5..=25.0)
                            .speed(0.2)
                            .suffix(" mm")
                            .max_decimals(1),
                    );
                    if h_resp.drag_stopped() || h_resp.lost_focus() {
                        changed = true;
                    }
                    ui.end_row();

                    ui.label("Winkel");
                    let a_resp = ui.add(
                        egui::DragValue::new(&mut self.flap_draft.angle_deg)
                            .range(20.0..=75.0)
                            .speed(1.0)
                            .suffix("°")
                            .max_decimals(0),
                    );
                    if a_resp.drag_stopped() || a_resp.lost_focus() {
                        changed = true;
                    }
                    ui.end_row();

                    ui.label("Min. Kante");
                    let m_resp = ui
                        .add(
                            egui::DragValue::new(&mut self.flap_draft.min_edge_length_mm)
                                .range(0.5..=15.0)
                                .speed(0.2)
                                .suffix(" mm")
                                .max_decimals(1),
                        )
                        .on_hover_text(
                            "Minimale Kantenlänge für automatische Klebelaschen (verhindert unklebbare Mikro-Laschen, Standard 1.8 mm)",
                        );
                    if m_resp.drag_stopped() || m_resp.lost_focus() {
                        changed = true;
                    }
                    ui.end_row();
                });

            ui.add_space(4.0);
            ui.horizontal(|ui| {
                if ui.button("Anwenden").clicked() || changed {
                    self.ctrl.update_flap_config(self.flap_draft);
                }
                if ui.button("Laschen Reset").clicked() {
                    self.ctrl.reset_flaps();
                }
            });
        });
    }

    #[allow(clippy::too_many_lines)]
    fn ui_tab_view(&mut self, ui: &mut egui::Ui) {
        // Card 1: 3D View Options
        section_card(ui, "3D-Ansicht", |ui| {
            ui.checkbox(&mut self.ctrl.view_3d.show_shaded, "Schattierte Flächen");
            ui.checkbox(&mut self.ctrl.view_3d.show_textures, "3D Texturen");
            ui.checkbox(
                &mut self.ctrl.view_3d.show_fold_colors,
                "Trennlinien (verbundene Kacheln)",
            )
            .on_hover_text(
                "Wenn deaktiviert, werden Trennstriche zusammenhängender Kacheln nur beim Hovern gezeigt",
            );
            ui.checkbox(
                &mut self.ctrl.view_3d.highlight_cut_seams,
                "Schnittkanten hervorheben",
            );
            ui.checkbox(&mut self.ctrl.view_3d.show_wireframe, "Drahtgitter");
            ui.checkbox(&mut self.ctrl.view_3d.show_quad_diagonals, "Quad-Diagonalen")
                .on_hover_text(
                    "Interne Teilungsdiagonalen (Slices) in Quads ein-/ausblenden. Schnittkanten und Hover bleiben immer sichtbar.",
                );
            ui.checkbox(&mut self.ctrl.view_3d.show_ground_grid, "Bodenraster");
            ui.checkbox(&mut self.ctrl.view_3d.backface_culling, "Backface Culling");
        });

        let comp_rows: Vec<(
            usize,
            String,
            usize,
            bool,
            foldcraft_core::ComponentUnfoldMode,
            foldcraft_core::ComponentBacking,
        )> = {
            let doc = self.ctrl.document();
            doc.mesh
                .as_ref()
                .map(|m| {
                    let mut counts = vec![0usize; m.components().len()];
                    for fid in 0..m.faces().len() {
                        if let Some(cid) = m.face_component_index(fid)
                            && let Some(c) = counts.get_mut(cid)
                        {
                            *c += 1;
                        }
                    }
                    m.components()
                        .iter()
                        .enumerate()
                        .map(|(cid, name)| {
                            (
                                cid,
                                name.clone(),
                                counts[cid],
                                !self.ctrl.hidden_components.contains(&cid),
                                doc.component_mode(cid),
                                doc.component_backing(cid),
                            )
                        })
                        .collect()
                })
                .unwrap_or_default()
        };

        if !comp_rows.is_empty() {
            ui.add_space(6.0);
            let title = format!("Komponenten ({})", comp_rows.len());
            section_card(ui, &title, |ui| {
                ui.horizontal(|ui| {
                    if ui
                        .small_button("CAD-Teile erkennen")
                        .on_hover_text(
                            "Erkennt dünne CAD-Platten (≤ 2.5 mm), runde Wellen als Wickelröhre und empfiehlt Karton-Träger (K1.0/K1.5/K2.0)",
                        )
                        .clicked()
                    {
                        self.ctrl.auto_detect_cad_plates(2.5);
                    }
                    if ui
                        .small_button("Scheibe +")
                        .on_hover_text(
                            "Parametrische Distanz-/Unterlegscheiben als Karton-Flachteile erzeugen",
                        )
                        .clicked()
                    {
                        self.show_washer_dialog = !self.show_washer_dialog;
                    }
                    if !self.ctrl.hidden_components.is_empty()
                        && ui.small_button("Alle einblenden").clicked()
                    {
                        self.ctrl.show_all_components();
                    }
                });
                if self.show_washer_dialog {
                    ui.add_space(4.0);
                    egui::Frame::group(ui.style()).show(ui, |ui| {
                        ui.label(egui::RichText::new("Distanz-/Unterlegscheibe").strong().small());
                        egui::Grid::new("washer_gen_grid")
                            .num_columns(2)
                            .spacing([6.0, 3.0])
                            .show(ui, |ui| {
                                ui.label("Außen-Ø (mm):");
                                ui.add(
                                    egui::DragValue::new(&mut self.washer_outer_mm)
                                        .range(3.0..=120.0)
                                        .speed(0.5),
                                );
                                ui.end_row();
                                ui.label("Innen-Ø (mm):");
                                let max_in = (self.washer_outer_mm - 1.2).max(1.0);
                                ui.add(
                                    egui::DragValue::new(&mut self.washer_inner_mm)
                                        .range(0.8..=max_in)
                                        .speed(0.2),
                                );
                                ui.end_row();
                                ui.label("Dicke (mm):");
                                ui.add(
                                    egui::DragValue::new(&mut self.washer_thick_mm)
                                        .range(0.2..=6.0)
                                        .speed(0.1),
                                );
                                ui.end_row();
                                ui.label("Stückzahl:");
                                ui.add(egui::DragValue::new(&mut self.washer_count).range(1..=12));
                                ui.end_row();
                            });
                        if ui.small_button("Hinzufügen & abwickeln").clicked() {
                            self.ctrl.add_washer(
                                self.washer_outer_mm,
                                self.washer_inner_mm,
                                self.washer_thick_mm,
                                self.washer_count,
                                20,
                            );
                            self.show_washer_dialog = false;
                        }
                    });
                    ui.add_space(4.0);
                }
                egui::ScrollArea::vertical()
                    .id_salt("components_list_scroll")
                    .max_height(200.0)
                    .show(ui, |ui| {
                        for (cid, name, face_count, visible, mode, backing) in comp_rows {
                            ui.horizontal(|ui| {
                                let eye_lbl = if visible { "●" } else { "○" };
                                if ui
                                    .small_button(eye_lbl)
                                    .on_hover_text(if visible {
                                        "Komponente ausblenden"
                                    } else {
                                        "Komponente einblenden"
                                    })
                                    .clicked()
                                {
                                    self.ctrl.toggle_component_visibility(cid);
                                }
                                let is_plate = mode != foldcraft_core::ComponentUnfoldMode::Solid3D;
                                if ui
                                    .selectable_label(is_plate, mode.short_label())
                                    .on_hover_text(format!(
                                        "Modus: {} (Klick wechselt: 3D → Platte 1× → Klapp 2× → Röhre)",
                                        mode.label()
                                    ))
                                    .clicked()
                                {
                                    self.ctrl.cycle_component_mode(cid);
                                }
                                let is_card = backing.is_cardboard();
                                if ui
                                    .selectable_label(is_card, backing.short_label())
                                    .on_hover_text(format!(
                                        "Träger: {} (Klick wechselt: Papier → Karton 1.0 → 1.5 → 2.0 mm für eigene Karton-Druckseite)",
                                        backing.label()
                                    ))
                                    .clicked()
                                {
                                    self.ctrl.cycle_component_backing(cid);
                                }
                                let btn_lbl = format!("{name} ({face_count})");
                                if ui
                                    .selectable_label(false, btn_lbl)
                                    .on_hover_text("Komponente auswählen")
                                    .clicked()
                                {
                                    self.ctrl.select_component(cid);
                                }
                            });
                        }
                    });
            });
        }

        ui.add_space(6.0);

        // Card 2: 2D Sheet Options
        section_card(ui, "2D-Schnittbogen", |ui| {
            ui.checkbox(&mut self.ctrl.view_2d.show_page_grid, "Papierseiten");
            ui.checkbox(&mut self.ctrl.view_2d.show_page_margins, "Druckränder");
            ui.checkbox(&mut self.ctrl.view_2d.fill_islands, "Bauteile füllen");
            ui.checkbox(&mut self.ctrl.view_2d.show_textures, "2D Texturen");
            ui.checkbox(&mut self.ctrl.view_2d.show_island_labels, "Insel-Nummern");
            ui.checkbox(
                &mut self.ctrl.view_2d.show_component_names,
                "Teilenamen (CAD)",
            )
            .on_hover_text("Zeigt CAD-/Blender-Komponentennamen direkt auf den 2D-Inseln");
            ui.checkbox(&mut self.ctrl.view_2d.show_flat_edges, "Flache Nähte");
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.label("Falten ab Winkel:");
                ui.add(
                    egui::DragValue::new(&mut self.ctrl.view_2d.min_fold_angle_deg)
                        .range(0.0..=45.0)
                        .speed(0.5)
                        .suffix("°")
                        .max_decimals(1),
                );
            });
        });

        ui.add_space(6.0);

        // Card 3: Materials & Textures
        section_card(ui, "Materialien & Texturen", |ui| {
            let mat_summaries: Vec<(String, [u8; 3], Option<(u32, u32)>)> = self
                .ctrl
                .document()
                .mesh
                .as_ref()
                .map(|m| {
                    m.materials()
                        .iter()
                        .map(|mat| {
                            (
                                mat.name.clone(),
                                mat.diffuse_color,
                                mat.diffuse_texture.as_ref().map(|t| (t.width, t.height)),
                            )
                        })
                        .collect()
                })
                .unwrap_or_default();

            if mat_summaries.is_empty() {
                ui.weak("Kein .mtl-Material geladen");
            } else {
                for (name, rgb, tex_dims) in mat_summaries {
                    let swatch = Color32::from_rgb(rgb[0], rgb[1], rgb[2]);
                    let desc = match tex_dims {
                        Some((w, h)) => format!("{name} ({w}×{h} px)"),
                        None => format!("{name} (Farbe)"),
                    };
                    legend_row(ui, swatch, &desc);
                }
            }

            ui.add_space(4.0);
            let mut show_tex =
                self.ctrl.view_3d.show_textures && self.ctrl.view_2d.show_textures;
            if ui
                .checkbox(&mut show_tex, "Alle Texturen (3D/2D/Export)")
                .changed()
            {
                self.ctrl.view_3d.show_textures = show_tex;
                self.ctrl.view_2d.show_textures = show_tex;
                self.ctrl.pdf_options.show_textures = show_tex;
            }
            egui::Grid::new("grid_tex_export")
                .num_columns(2)
                .spacing([8.0, 4.0])
                .show(ui, |ui| {
                    ui.label("Beschnitt (Bleed)");
                    ui.add(
                        egui::DragValue::new(&mut self.ctrl.pdf_options.bleed_mm)
                            .range(0.0..=5.0)
                            .speed(0.1)
                            .suffix(" mm")
                            .max_decimals(1),
                    );
                    ui.end_row();

                    ui.label("Auflösung");
                    ui.add(
                        egui::DragValue::new(&mut self.ctrl.pdf_options.texture_dpi)
                            .range(72.0..=300.0)
                            .speed(5.0)
                            .suffix(" DPI")
                            .max_decimals(0),
                    );
                    ui.end_row();
                });
        });

        ui.add_space(6.0);

        // Card 4: Line Legend
        section_card(ui, "Linienlegende", |ui| {
            legend_row(ui, to_color32(palette::CUT_LINE_2D), "Schnittkante (2D)");
            legend_row(ui, to_color32(palette::CUT_LINE_3D), "Schnittnaht (3D orange)");
            legend_row(ui, to_color32(palette::MOUNTAIN_FOLD), "Bergfalte (rot gestrichelt)");
            legend_row(ui, to_color32(palette::VALLEY_FOLD), "Talfalte (blau Strich-Punkt)");
            legend_row(ui, to_color32(palette::HOVER_EDGE), "3D↔2D Hover / Partnernaht");
        });
    }

    #[allow(clippy::too_many_lines)]
    fn ui_tab_print_info(&mut self, ui: &mut egui::Ui) {
        // Card 1: Paper & PDF/SVG Export
        section_card(ui, "Papier & Druck-Export", |ui| {
            egui::Grid::new("grid_paper")
                .num_columns(2)
                .spacing([8.0, 6.0])
                .show(ui, |ui| {
                    ui.label("Format");
                    let current_preset = self.ctrl.paper_preset;
                    egui::ComboBox::from_id_salt("paper_preset_combo")
                        .width(136.0)
                        .selected_text(current_preset.label())
                        .show_ui(ui, |ui| {
                            for preset in PaperPreset::ALL {
                                if ui
                                    .selectable_label(current_preset == preset, preset.label())
                                    .clicked()
                                {
                                    if preset == PaperPreset::Custom {
                                        self.ctrl.paper_preset = PaperPreset::Custom;
                                    } else {
                                        self.ctrl.set_paper_preset(preset);
                                        self.sync_draft_from_document();
                                    }
                                }
                            }
                        });
                    ui.end_row();

                    ui.label("Schnitt / Falte");
                    ui.horizontal(|ui| {
                        ui.add(
                            egui::DragValue::new(&mut self.ctrl.pdf_options.cut_stroke_mm)
                                .range(0.05..=2.0)
                                .speed(0.05)
                                .suffix(" mm")
                                .max_decimals(2),
                        )
                        .on_hover_text("Dicke der Schnittkanten (PDF & SVG)");
                        ui.add(
                            egui::DragValue::new(&mut self.ctrl.pdf_options.fold_stroke_mm)
                                .range(0.05..=1.5)
                                .speed(0.05)
                                .suffix(" mm")
                                .max_decimals(2),
                        )
                        .on_hover_text("Dicke der Falzkanten (PDF & SVG)");
                    });
                    ui.end_row();

                    ui.label("Schnittfarbe");
                    ui.horizontal(|ui| {
                        ui.selectable_value(
                            &mut self.ctrl.pdf_options.cut_color_gray,
                            false,
                            "Schwarz",
                        );
                        ui.selectable_value(
                            &mut self.ctrl.pdf_options.cut_color_gray,
                            true,
                            "Dezent Grau",
                        );
                    });
                    ui.end_row();
                });

            ui.add_space(4.0);
            ui.weak("Papier & Rand (mm):");
            ui.horizontal(|ui| {
                ui.add(
                    egui::DragValue::new(&mut self.custom_page_w)
                        .range(50.0..=1500.0)
                        .speed(1.0)
                        .prefix("B ")
                        .max_decimals(0),
                );
                ui.add(
                    egui::DragValue::new(&mut self.custom_page_h)
                        .range(50.0..=1500.0)
                        .speed(1.0)
                        .prefix("H ")
                        .max_decimals(0),
                );
                ui.add(
                    egui::DragValue::new(&mut self.custom_margin)
                        .range(0.0..=60.0)
                        .speed(0.5)
                        .prefix("R ")
                        .max_decimals(0),
                );
            });
            if ui.button("Papier anwenden").clicked() {
                self.ctrl.set_custom_paper_mm(
                    self.custom_page_w,
                    self.custom_page_h,
                    self.custom_margin,
                );
            }

            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.label("Min. Abstand (mm):");
                let resp = ui.add(
                    egui::DragValue::new(&mut self.island_spacing_draft)
                        .range(0.0..=50.0)
                        .speed(0.5)
                        .max_decimals(1),
                );
                if resp.lost_focus()
                    || (resp.changed() && !ui.input(|i| i.pointer.any_down()))
                    || ui
                        .button("Anordnen")
                        .on_hover_text(
                            "Inseln papiersparend anordnen und Klebekanten/Laschen aufeinander ausrichten",
                        )
                        .clicked()
                {
                    self.ctrl
                        .set_island_spacing_mm(self.island_spacing_draft);
                }
            });

            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.checkbox(
                    &mut self.ctrl.pdf_options.show_fold_lines,
                    "Falzkanten drucken",
                )
                .on_hover_text(
                    "Berg-/Talfalzkanten inkl. Falzlinien an Klebelaschen drucken (Laschen-Außenkontur bleibt immer sichtbar)",
                );
                ui.checkbox(
                    &mut self.ctrl.pdf_options.show_edge_ids,
                    "Kanten-Nr. drucken",
                )
                .on_hover_text(
                    "Klebepaar-Nummern im PDF/SVG drucken (unabhängig vom 2D-Editor)",
                );
            });
            ui.horizontal(|ui| {
                ui.checkbox(
                    &mut self.ctrl.pdf_options.show_cut_lines,
                    "Schnittkanten drucken",
                )
                .on_hover_text(
                    "Äußere Schnittkanten ohne Klebelasche drucken (Laschen-Konturen bleiben immer sichtbar)",
                );
                ui.checkbox(
                    &mut self.ctrl.pdf_options.show_island_labels,
                    "Insel-Nr. drucken",
                )
                .on_hover_text(
                    "Insel-Nummern (#1, #2, …) im PDF/SVG drucken (unabhängig vom 2D-Editor)",
                );
            });
            ui.checkbox(
                &mut self.ctrl.pdf_options.show_component_names,
                "Teilenamen drucken (CAD)",
            )
            .on_hover_text(
                "Druckt CAD-/Blender-Komponentennamen direkt auf die Inseln im PDF/SVG",
            );
            ui.checkbox(
                &mut self.ctrl.pdf_options.show_assembly_guides,
                "Montagehilfen (Grundrisse & 0°)",
            )
            .on_hover_text(
                "Zeichnet gestrichelte Klebe-Grundrisse aufstehender Bauteile und 0°-Phasenmarken auf Nocken/Wellen",
            );
            ui.checkbox(
                &mut self.ctrl.pdf_options.show_registration_marks,
                "Passmarken (Ecken)",
            );
            ui.checkbox(
                &mut self.ctrl.pdf_options.show_header_footer,
                "Kopf-/Fußzeile + 50mm-Test",
            );
            ui.checkbox(
                &mut self.ctrl.pdf_options.skip_empty_pages,
                "Leere Seiten überspringen",
            );
            ui.checkbox(
                &mut self.ctrl.svg_plotter_mode,
                "Plotter-SVG (Inkscape-Ebenen, ohne Füllung)",
            )
            .on_hover_text(
                "Exportiert SVG mit Ebenen für Cricut, Silhouette & Inkscape ohne Hintergrund/Text",
            );

            ui.horizontal(|ui| {
                ui.label("PDF-Seiten:");
                ui.add(
                    egui::TextEdit::singleline(&mut self.pdf_page_range_input)
                        .desired_width(96.0)
                        .hint_text("Alle (z.B. 1-3, 5)"),
                )
                .on_hover_text("Optionaler Seitenbereich beim Nachdrucken, z.B. 1-3, 5");
            });

            ui.add_space(6.0);
            ui.horizontal(|ui| {
                if icon_button(
                    ui,
                    Icon::Export,
                    Some("PDF…"),
                    true,
                    "Mehrseitiges 1:1 Druck-PDF exportieren (Ctrl+P)",
                )
                .clicked()
                {
                    self.export_pdf_dialog();
                }
                if icon_button(
                    ui,
                    Icon::Export,
                    Some("SVG…"),
                    true,
                    "1:1 Millimeter-SVG exportieren (Ctrl+E)",
                )
                .clicked()
                {
                    self.export_svg_dialog();
                }
                if icon_button(
                    ui,
                    Icon::Export,
                    Some("DXF…"),
                    true,
                    "DXF R12 mit Ebenen CUT / CUTOUT / MOUNTAIN_FOLD / VALLEY_FOLD exportieren",
                )
                .clicked()
                {
                    self.export_dxf_dialog();
                }
            });

            ui.add_space(6.0);
            ui.separator();
            ui.add_space(4.0);
            ui.strong("Bauanleitung (PDF)");
            ui.horizontal(|ui| {
                ui.label("Schritte/Seite:");
                for n in [1usize, 2, 4, 6, 8] {
                    let selected = self.ctrl.guide_options.steps_per_page == n;
                    if ui.selectable_label(selected, format!("{n}")).clicked() {
                        self.ctrl.guide_options.steps_per_page = n;
                    }
                }
            });
            ui.horizontal_wrapped(|ui| {
                ui.checkbox(
                    &mut self.ctrl.guide_options.include_parts_index,
                    "Teile-Übersicht",
                );
                ui.checkbox(&mut self.ctrl.guide_options.colored, "Farbig");
                ui.checkbox(&mut self.ctrl.guide_options.show_textures, "Textur (dezent)")
                    .on_hover_text(
                        "Druckt die 2D-Textur aufgehellt unter die Falz- und Klebelinien (Standard: aus)",
                    );
                ui.checkbox(
                    &mut self.ctrl.guide_options.show_component_names,
                    "Teilenamen",
                )
                .on_hover_text("Zeigt CAD-/Blender-Komponentennamen in Übersicht & Schritten");
            });
            if icon_button(
                ui,
                Icon::Export,
                Some("Bauanleitung PDF…"),
                true,
                "Druckbare Schritt-für-Schritt-Bauanleitung als farbiges A4-PDF exportieren",
            )
            .clicked()
            {
                self.export_guide_pdf_dialog();
            }
        });

        ui.add_space(6.0);

        // Card 2: Compact Model & Pattern Statistics
        let doc = self.ctrl.document();
        let doc_name = doc.name.clone();
        let mesh_stats = doc.mesh.as_deref().map(foldcraft_core::Mesh::stats);
        let pat_summary = doc.pattern.as_ref().map(|pat| {
            (
                pat.islands.len(),
                pat.joined_edges.len(),
                pat.cut_edges.len(),
                doc.forced_cuts.len(),
                doc.preferred_joins.len(),
                pat.total_flap_count(),
                doc.flap_overrides.len(),
                pat.sheet_bbox.width(),
                pat.sheet_bbox.height(),
                doc.config.scale,
            )
        });

        section_card(ui, "Modell- & Bogen-Info", |ui| {
            ui.strong(&doc_name);
            ui.add_space(2.0);
            egui::Grid::new("grid_stats")
                .num_columns(2)
                .spacing([12.0, 3.0])
                .show(ui, |ui| {
                    if let Some(stats) = mesh_stats {
                        let size = stats.bbox.size();
                        ui.weak("Geometrie");
                        ui.label(format!("{} V · {} △", stats.vertex_count, stats.face_count));
                        ui.end_row();

                        ui.weak("Kanten");
                        ui.label(format!(
                            "{} (B:{} T:{} F:{})",
                            stats.edge_count,
                            stats.mountain_edge_count,
                            stats.valley_edge_count,
                            stats.flat_edge_count
                        ));
                        ui.end_row();

                        ui.weak("Größe (3D)");
                        ui.label(format!("{:.1} × {:.1} × {:.1}", size.x, size.y, size.z));
                        ui.end_row();
                    }
                    if let Some((
                        islands,
                        joined,
                        cuts,
                        forced_cuts,
                        pref_joins,
                        flaps,
                        flap_ov,
                        sw,
                        sh,
                        scale,
                    )) = pat_summary
                    {
                        ui.weak("Inseln");
                        ui.label(format!("{islands} Bauteile"));
                        ui.end_row();

                        ui.weak("Falt / Schnitt");
                        ui.label(format!("{joined} / {cuts}"));
                        ui.end_row();

                        ui.weak("Manuelle Nähte");
                        ui.label(format!("{forced_cuts} Cut · {pref_joins} Join"));
                        ui.end_row();

                        ui.weak("Klebelaschen");
                        ui.label(format!("{flaps} (manuell: {flap_ov})"));
                        ui.end_row();

                        ui.weak("Bogenfläche");
                        ui.label(format!("{sw:.0} × {sh:.0} mm"));
                        ui.end_row();

                        ui.weak("Maßstab");
                        ui.label(format!("{scale:.3} mm/Einh."));
                        ui.end_row();
                    }
                });
        });

        ui.add_space(6.0);

        // Card 3: Undo/Redo Command History
        section_card(ui, "Befehlsverlauf", |ui| {
            let undo_labels = self.ctrl.engine.undo_labels();
            let redo_labels = self.ctrl.engine.redo_labels();
            if undo_labels.is_empty() && redo_labels.is_empty() {
                ui.weak("Noch keine Aktionen");
            } else {
                let mut target_undo: Option<usize> = None;
                let mut target_redo: Option<usize> = None;

                for (idx, label) in undo_labels.iter().enumerate() {
                    let is_current = idx + 1 == undo_labels.len();
                    let prefix = if is_current { "● " } else { "  " };
                    if ui
                        .selectable_label(is_current, format!("{prefix}{}. {label}", idx + 1))
                        .clicked()
                        && !is_current
                    {
                        target_undo = Some(idx + 1);
                    }
                }
                for (idx, label) in redo_labels.iter().enumerate() {
                    if ui
                        .selectable_label(
                            false,
                            egui::RichText::new(format!("  ↪ {label}")).weak(),
                        )
                        .clicked()
                    {
                        target_redo = Some(idx + 1);
                    }
                }

                if let Some(len) = target_undo {
                    self.ctrl.engine.undo_to(len);
                    self.sync_draft_from_document();
                    self.ctrl.status_message = "Verlaufsschritt wiederhergestellt".to_string();
                } else if let Some(steps) = target_redo {
                    self.ctrl.engine.redo_steps(steps);
                    self.sync_draft_from_document();
                    self.ctrl.status_message = "Verlaufsschritt erneut ausgeführt".to_string();
                }
            }
        });
    }

    fn ui_viewport_3d(&mut self, ui: &mut egui::Ui) -> (Rect2, bool) {
        let available = ui.available_size();
        let (response, painter) = ui.allocate_painter(available, Sense::click_and_drag());
        let rect = response.rect;
        let vp = rect_to_viewport(rect);

        painter.rect_filled(
            rect,
            egui::CornerRadius::ZERO,
            to_color32(self.ctrl.theme.viewport_3d_bg()),
        );

        // Camera drag (Orbit / Pan / Zoom work smoothly in all tools; clean click triggers Cut/Join)
        if response.dragged_by(PointerButton::Primary) {
            let d = response.drag_delta();
            self.ctrl.assembly_anim.clear_camera_goal();
            self.ctrl.camera_3d.orbit(f64::from(d.x), f64::from(d.y));
        } else if response.dragged_by(PointerButton::Secondary)
            || response.dragged_by(PointerButton::Middle)
        {
            let d = response.drag_delta();
            self.ctrl.assembly_anim.clear_camera_goal();
            self.ctrl
                .camera_3d
                .pan(f64::from(d.x), f64::from(d.y), vp.height);
        }
        if response.hovered() {
            let scroll = ui.ctx().input(|i| i.smooth_scroll_delta.y);
            if scroll.abs() > 0.01 {
                self.ctrl.assembly_anim.clear_camera_goal();
                self.ctrl.camera_3d.zoom(f64::from(scroll));
            }
        }
        if response.double_clicked() && self.ctrl.interaction.tool == ToolMode::Navigate {
            self.ctrl.fit_3d_camera();
        }

        // Project scene using cached seam-gap split vertices for fast orbiting and hovering
        let mut scene_3d = self.ctrl.build_scene_3d_for_viewport(vp);

        let is_camera_dragging = response.dragged_by(PointerButton::Primary)
            || response.dragged_by(PointerButton::Secondary)
            || response.dragged_by(PointerButton::Middle);

        if response.hovered() && !is_camera_dragging && !self.ctrl.is_dragging_island() {
            if let Some(pos) = response.hover_pos() {
                let cursor = Vec2::new(f64::from(pos.x), f64::from(pos.y));
                let prev = (
                    self.ctrl.interaction.hovered_edge,
                    self.ctrl.interaction.hovered_face,
                    self.ctrl.interaction.hovered_island,
                );
                self.ctrl.hover_3d(cursor, vp, &scene_3d);
                if (
                    self.ctrl.interaction.hovered_edge,
                    self.ctrl.interaction.hovered_face,
                    self.ctrl.interaction.hovered_island,
                ) != prev
                {
                    scene_3d = self.ctrl.build_scene_3d_for_viewport(vp);
                }
            }
        }

        if response.clicked_by(PointerButton::Primary)
            && let Some(pos) = response.interact_pointer_pos()
        {
            let (shift_held, ctrl_held) = ui
                .ctx()
                .input(|i| (i.modifiers.shift, i.modifiers.command || i.modifiers.ctrl));
            let cursor = Vec2::new(f64::from(pos.x), f64::from(pos.y));
            self.ctrl
                .click_3d_with_mods(cursor, vp, &scene_3d, shift_held, ctrl_held);
            scene_3d = self.ctrl.build_scene_3d_for_viewport(vp);
        }

        let clipped = painter.with_clip_rect(rect);
        paint_scene_3d(&clipped, &scene_3d, &self.gpu_textures);

        if self.ctrl.assembly_anim.active {
            let dt = ui.ctx().input(|i| i.stable_dt).clamp(0.0, 0.05);
            if self.ctrl.assembly_tick(dt) {
                ui.ctx().request_repaint();
            }
            self.ui_assembly_playback_bar(ui.ctx(), rect);
        } else if response.hovered()
            && !is_camera_dragging
            && let Some(summary) = self.format_hover_summary()
        {
            // Calm bottom-left hover inspection pill (only inside hovered viewport, zero sidebar jump!)
            paint_hover_pill(&clipped, rect, &summary, self.ctrl.theme == UiTheme::Dark);
        }

        (vp, response.hovered())
    }

    fn ui_assembly_playback_bar(&mut self, ctx: &egui::Context, viewport_rect: egui::Rect) {
        let total = self
            .ctrl
            .assembly_anim
            .plan()
            .map_or(0, |p| p.steps.len());
        if total == 0 {
            return;
        }
        let step_info = self.ctrl.assembly_anim.current_step_info().cloned();
        let bg = if self.ctrl.theme == UiTheme::Dark {
            Color32::from_rgba_unmultiplied(24, 30, 38, 232)
        } else {
            Color32::from_rgba_unmultiplied(248, 250, 252, 240)
        };
        let border = if self.ctrl.theme == UiTheme::Dark {
            Color32::from_rgb(56, 68, 82)
        } else {
            Color32::from_rgb(203, 213, 225)
        };
        let max_w = (viewport_rect.width() - 24.0).max(220.0);

        egui::Area::new(egui::Id::unique("assembly_playback_bar"))
            .order(egui::Order::Foreground)
            .fixed_pos(egui::pos2(
                viewport_rect.center().x,
                viewport_rect.max.y - 12.0,
            ))
            .pivot(egui::Align2::CENTER_BOTTOM)
            .show(ctx, |ui| {
                egui::Frame::NONE
                    .fill(bg)
                    .stroke(egui::Stroke::new(1.0, border))
                    .corner_radius(egui::CornerRadius::same(8))
                    .inner_margin(egui::Margin::symmetric(10, 6))
                    .show(ui, |ui| {
                        ui.set_max_width(max_w);
                        ui.vertical(|ui| {
                            ui.spacing_mut().item_spacing.y = 4.0;
                            // Top row: Prev / Play / Next / Loop / Step label / Speed / Close
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 5.0;
                                if ui
                                    .button("◄")
                                    .on_hover_text("Vorheriger Schritt (←)")
                                    .clicked()
                                {
                                    self.ctrl.assembly_step_prev();
                                    ctx.request_repaint();
                                }
                                let is_paused = self.ctrl.assembly_anim.paused;
                                let is_playing = !is_paused
                                    && (self.ctrl.assembly_anim.playing
                                        || self.ctrl.assembly_anim.progress < 1.0);
                                if ui
                                    .selectable_label(is_playing, "▸ Play")
                                    .on_hover_text("Abspielen / Fortsetzen (Leertaste)")
                                    .clicked()
                                {
                                    self.ctrl.assembly_play();
                                    ctx.request_repaint();
                                }
                                let is_paused = self.ctrl.assembly_anim.paused;
                                if ui
                                    .selectable_label(is_paused, "❚❚ Pause")
                                    .on_hover_text("Animation am aktuellen Frame anhalten / fortsetzen")
                                    .clicked()
                                {
                                    self.ctrl.assembly_toggle_pause();
                                    if !self.ctrl.assembly_anim.paused {
                                        ctx.request_repaint();
                                    }
                                }
                                if ui
                                    .button("►")
                                    .on_hover_text("Nächster Schritt (→)")
                                    .clicked()
                                {
                                    self.ctrl.assembly_step_next();
                                    ctx.request_repaint();
                                }
                                ui.toggle_value(&mut self.ctrl.assembly_anim.loop_step, "↻ Loop")
                                    .on_hover_text("Einflug-Animation des aktuellen Schritts wiederholen");
                                if ui
                                    .toggle_value(
                                        &mut self.ctrl.assembly_anim.auto_camera,
                                        "⌖ Auto-Kamera",
                                    )
                                    .on_hover_text(
                                        "Kamera bei jedem Schritt sanft auf Bauteil und grüne Klebenaht schwenken",
                                    )
                                    .changed()
                                {
                                    if self.ctrl.assembly_anim.auto_camera {
                                        self.ctrl.assembly_focus_current_step();
                                        ctx.request_repaint();
                                    } else {
                                        self.ctrl.assembly_anim.clear_camera_goal();
                                    }
                                }

                                ui.separator();
                                if let Some(info) = &step_info {
                                    let comp_prefix = {
                                        let doc = self.ctrl.document();
                                        doc.mesh
                                            .as_ref()
                                            .zip(doc.pattern.as_ref())
                                            .and_then(|(m, p)| {
                                                let isl = p.islands.get(info.island_idx)?;
                                                let first_f = isl.faces.first()?;
                                                m.face_component_name(first_f.face_id)
                                            })
                                            .map(|n| format!("{n} · "))
                                            .unwrap_or_default()
                                    };
                                    ui.strong(format!(
                                        "Schritt {}/{} · {comp_prefix}{} · S.{}",
                                        info.step_number, total, info.part_label, info.sheet_page
                                    ));
                                    if info.is_closing_part {
                                        ui.colored_label(
                                            Color32::from_rgb(232, 130, 48),
                                            "(Abschluss)",
                                        );
                                    }
                                }

                                ui.separator();
                                for spd in [0.5_f32, 1.0, 2.0] {
                                    let sel = (self.ctrl.assembly_anim.speed - spd).abs() < 0.05;
                                    let lbl = if (spd - 0.5).abs() < 0.01 {
                                        "0.5x"
                                    } else if (spd - 1.0).abs() < 0.01 {
                                        "1x"
                                    } else {
                                        "2x"
                                    };
                                    if ui
                                        .selectable_label(sel, lbl)
                                        .on_hover_text(format!("Animationsgeschwindigkeit {lbl}"))
                                        .clicked()
                                    {
                                        self.ctrl.assembly_anim.speed = spd;
                                        if self.ctrl.assembly_anim.progress >= 1.0
                                            && !self.ctrl.assembly_anim.playing
                                        {
                                            self.ctrl.assembly_anim.replay_current_step();
                                        }
                                        self.ctrl.assembly_anim.paused = false;
                                        ctx.request_repaint();
                                    }
                                }
                                if ui
                                    .button("✕")
                                    .on_hover_text("3D-Bauanleitung beenden")
                                    .clicked()
                                {
                                    self.ctrl.toggle_assembly_mode();
                                }
                            });

                            // Bottom row: step slider, fly-in progress, explode slider
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 8.0;
                                let mut step_val = self.ctrl.assembly_anim.current_step + 1;
                                ui.label("Schritt");
                                if ui
                                    .add(
                                        egui::Slider::new(&mut step_val, 1..=total)
                                            .show_value(false),
                                    )
                                    .changed()
                                {
                                    self.ctrl.assembly_set_step(step_val - 1);
                                    ctx.request_repaint();
                                }
                                ui.label("Einflug");
                                let mut prog = self.ctrl.assembly_anim.progress * 100.0;
                                let prog_before = prog;
                                let prog_resp = ui.add(
                                    egui::Slider::new(&mut prog, 0.0..=100.0)
                                        .suffix("%")
                                        .max_decimals(0),
                                );
                                if prog_resp.dragged()
                                    || (prog_resp.changed()
                                        && prog_resp.has_focus()
                                        && (prog - prog_before).abs() > 0.01)
                                {
                                    self.ctrl.assembly_anim.playing = false;
                                    self.ctrl.assembly_anim.paused = true;
                                    self.ctrl.assembly_anim.progress = (prog / 100.0).clamp(0.0, 1.0);
                                }
                                ui.label("Explosion");
                                let mut exp = self.ctrl.assembly_anim.explode * 100.0;
                                if ui
                                    .add(
                                        egui::Slider::new(&mut exp, 0.0..=100.0)
                                            .suffix("%")
                                            .max_decimals(0),
                                    )
                                    .changed()
                                {
                                    self.ctrl.assembly_anim.explode = (exp / 100.0).clamp(0.0, 1.0);
                                }
                            });
                        });
                    });
            });

        if self.ctrl.assembly_anim.has_camera_goal()
            || (!self.ctrl.assembly_anim.paused
                && (self.ctrl.assembly_anim.progress < 1.0
                    || self.ctrl.assembly_anim.playing
                    || self.ctrl.assembly_anim.loop_step))
        {
            ctx.request_repaint();
        }
    }

    fn ui_viewport_2d(&mut self, ui: &mut egui::Ui) -> (Rect2, bool) {
        let available = ui.available_size();
        let (response, painter) = ui.allocate_painter(available, Sense::click_and_drag());
        let rect = response.rect;
        let vp = rect_to_viewport(rect);
        self.last_vp_2d = Some(vp);

        painter.rect_filled(
            rect,
            egui::CornerRadius::ZERO,
            to_color32(self.ctrl.theme.viewport_2d_bg()),
        );

        let prev_sync = (
            self.ctrl.interaction.selected_island,
            self.ctrl.interaction.selected_islands.len(),
            self.ctrl.interaction.hovered_island,
            self.ctrl.interaction.hovered_edge,
            self.ctrl.interaction.hovered_face,
            self.ctrl.interaction.hovered_rotate_handle,
            self.ctrl.interaction.selected_flap_edges.len(),
        );

        let (shift_held, ctrl_held, primary_down, secondary_down, latest_pos) =
            ui.ctx().input(|i| {
                (
                    i.modifiers.shift,
                    i.modifiers.command || i.modifiers.ctrl,
                    i.pointer.primary_down(),
                    i.pointer.secondary_down(),
                    i.pointer.latest_pos(),
                )
            });
        let pointer_pos = response
            .interact_pointer_pos()
            .or_else(|| response.hover_pos())
            .or(latest_pos)
            .map(|p| Vec2::new(f64::from(p.x), f64::from(p.y)));
        let press_origin = ui
            .ctx()
            .input(|i| i.pointer.press_origin())
            .map(|p| Vec2::new(f64::from(p.x), f64::from(p.y)))
            .or(pointer_pos);

        // Handle direct 2D island move/rotate dragging (including green rotation handle),
        // left-drag marquee box multi-selection of islands on empty background,
        // 2D marquee box selection of flaps (EditFlaps), knife cut (KnifeCut),
        // OR 2D camera panning (right or middle mouse button).
        let allow_island_drag = matches!(
            self.ctrl.interaction.tool,
            ToolMode::Navigate | ToolMode::MoveRotateIsland
        );
        if allow_island_drag {
            if response.drag_started_by(PointerButton::Primary)
                && let Some(start_cursor) = press_origin
            {
                if !self.ctrl.begin_island_drag(start_cursor, vp, shift_held) {
                    // Empty 2D background left-drag -> multi-select islands with a marquee box!
                    self.ctrl.begin_island_marquee(start_cursor);
                }
            } else if self.ctrl.interaction.tool == ToolMode::MoveRotateIsland
                && response.drag_started_by(PointerButton::Secondary)
                && let Some(start_cursor) = press_origin
            {
                let _ = self.ctrl.begin_island_drag(start_cursor, vp, true);
            }

            if self.ctrl.is_dragging_island() {
                if let Some(cursor) = pointer_pos {
                    self.ctrl.update_island_drag_ex(cursor, vp, shift_held);
                }
                // Check global button state in addition to `drag_stopped()` so an island can
                // NEVER get stuck on the cursor even if the context bar appears or cursor leaves rect.
                if response.drag_stopped() || (!primary_down && !secondary_down) {
                    self.ctrl.commit_island_drag();
                    ui.ctx().request_repaint();
                }
            } else if self.ctrl.is_dragging_island_marquee() {
                if let Some(cursor) = pointer_pos {
                    self.ctrl.update_island_marquee(cursor);
                }
                if response.drag_stopped() || !primary_down {
                    self.ctrl
                        .commit_island_marquee(vp, shift_held || ctrl_held);
                    ui.ctx().request_repaint();
                }
            } else if response.dragged_by(PointerButton::Secondary)
                || response.dragged_by(PointerButton::Middle)
            {
                let d = response.drag_delta();
                self.ctrl
                    .camera_2d
                    .pan(Vec2::new(f64::from(d.x), f64::from(d.y)));
            }
        } else if self.ctrl.interaction.tool == ToolMode::EditFlaps {
            if response.drag_started_by(PointerButton::Primary)
                && let Some(start_cursor) = press_origin
            {
                self.ctrl.begin_flap_marquee(start_cursor);
            }
            if self.ctrl.is_dragging_flap_marquee() {
                if let Some(cursor) = pointer_pos {
                    self.ctrl.update_flap_marquee(cursor);
                }
                if response.drag_stopped() || !primary_down {
                    self.ctrl.commit_flap_marquee(vp, shift_held || ctrl_held);
                    ui.ctx().request_repaint();
                }
            } else if response.dragged_by(PointerButton::Secondary)
                || response.dragged_by(PointerButton::Middle)
            {
                let d = response.drag_delta();
                self.ctrl
                    .camera_2d
                    .pan(Vec2::new(f64::from(d.x), f64::from(d.y)));
            }
        } else if self.ctrl.interaction.tool == ToolMode::KnifeCut {
            if response.drag_started_by(PointerButton::Primary)
                && let Some(start_cursor) = press_origin
            {
                self.ctrl.begin_knife_cut(start_cursor);
            }
            if self.ctrl.is_dragging_knife() {
                if response.clicked_by(PointerButton::Secondary) {
                    self.ctrl.cancel_knife_cut();
                } else {
                    if let Some(cursor) = pointer_pos {
                        self.ctrl.update_knife_cut(cursor, shift_held);
                    }
                    if response.drag_stopped() || !primary_down {
                        self.ctrl.commit_knife_cut(vp);
                        ui.ctx().request_repaint();
                    }
                }
            } else if response.dragged_by(PointerButton::Secondary)
                || response.dragged_by(PointerButton::Middle)
            {
                let d = response.drag_delta();
                self.ctrl
                    .camera_2d
                    .pan(Vec2::new(f64::from(d.x), f64::from(d.y)));
            }
        } else if response.dragged() {
            let d = response.drag_delta();
            self.ctrl
                .camera_2d
                .pan(Vec2::new(f64::from(d.x), f64::from(d.y)));
        }

        if response.hovered() {
            let (scroll, hover_pos) = ui
                .ctx()
                .input(|i| (i.smooth_scroll_delta.y, i.pointer.hover_pos()));
            if scroll.abs() > 0.01 {
                let cursor = hover_pos.map_or_else(
                    || vp.center(),
                    |p| Vec2::new(f64::from(p.x), f64::from(p.y)),
                );
                self.ctrl
                    .camera_2d
                    .zoom_at(f64::from(scroll), cursor, vp);
            }
            if !self.ctrl.is_dragging_island()
                && !self.ctrl.is_dragging_island_marquee()
                && !self.ctrl.is_dragging_flap_marquee()
                && !self.ctrl.is_dragging_knife()
                && let Some(p) = hover_pos
            {
                self.ctrl
                    .hover_2d(Vec2::new(f64::from(p.x), f64::from(p.y)), vp);
            }
        }

        if response.clicked_by(PointerButton::Primary)
            && let Some(cursor) = pointer_pos
        {
            self.ctrl
                .click_2d_with_mods(cursor, vp, shift_held, ctrl_held);
            ui.ctx().request_repaint();
        }

        if response.double_clicked()
            && self.ctrl.interaction.tool == ToolMode::Navigate
            && self.ctrl.interaction.hovered_island.is_none()
            && self.ctrl.interaction.hovered_rotate_handle.is_none()
        {
            self.ctrl.fit_2d_camera(vp);
        }

        if allow_island_drag {
            if self.ctrl.is_dragging_island() {
                ui.ctx()
                    .output_mut(|o| o.cursor_icon = egui::CursorIcon::Grabbing);
            } else if self.ctrl.is_dragging_island_marquee() {
                ui.ctx()
                    .output_mut(|o| o.cursor_icon = egui::CursorIcon::Crosshair);
            } else if response.hovered() && self.ctrl.interaction.hovered_rotate_handle.is_some() {
                ui.ctx()
                    .output_mut(|o| o.cursor_icon = egui::CursorIcon::PointingHand);
            } else if response.hovered() && self.ctrl.interaction.hovered_island.is_some() {
                ui.ctx()
                    .output_mut(|o| o.cursor_icon = egui::CursorIcon::Grab);
            }
        } else if (self.ctrl.interaction.tool == ToolMode::EditFlaps
            && self.ctrl.is_dragging_flap_marquee())
            || (self.ctrl.interaction.tool == ToolMode::KnifeCut
                && (response.hovered() || self.ctrl.is_dragging_knife()))
        {
            ui.ctx()
                .output_mut(|o| o.cursor_icon = egui::CursorIcon::Crosshair);
        }

        // Request an immediate repaint so the 3D viewport (painted earlier in this frame)
        // updates its synchronized highlight/selection without waiting for another mouse event.
        if (
            self.ctrl.interaction.selected_island,
            self.ctrl.interaction.selected_islands.len(),
            self.ctrl.interaction.hovered_island,
            self.ctrl.interaction.hovered_edge,
            self.ctrl.interaction.hovered_face,
            self.ctrl.interaction.hovered_rotate_handle,
            self.ctrl.interaction.selected_flap_edges.len(),
        ) != prev_sync
        {
            ui.ctx().request_repaint();
        }

        let scene_2d = self.ctrl.build_scene_2d_for_viewport(vp);
        self.last_page_cols = scene_2d.page_cols;
        self.last_page_rows = scene_2d.page_rows;
        self.last_overlap_count = scene_2d.overlapping_islands.len();
        self.last_margin_warn_count = scene_2d.out_of_margin_islands.len();

        let clipped = painter.with_clip_rect(rect);
        paint_scene_2d(&clipped, &scene_2d, &self.gpu_textures);

        if self.ctrl.document().mesh.is_some() && self.ctrl.document().pattern.is_none() {
            let text_col = if self.ctrl.theme == UiTheme::Dark {
                Color32::from_rgb(175, 186, 200)
            } else {
                Color32::from_rgb(78, 88, 102)
            };
            let bg_col = if self.ctrl.theme == UiTheme::Dark {
                Color32::from_rgba_unmultiplied(24, 30, 38, 215)
            } else {
                Color32::from_rgba_unmultiplied(248, 250, 252, 225)
            };
            let center = rect.center();
            let galley = clipped.layout_no_wrap(
                "Noch nicht abgewickelt – klicke auf „Abwickeln“".to_string(),
                egui::FontId::proportional(14.0),
                text_col,
            );
            let box_rect = egui::Rect::from_center_size(
                center,
                galley.size() + EguiVec2::new(24.0, 14.0),
            );
            clipped.rect_filled(box_rect, egui::CornerRadius::same(8), bg_col);
            clipped.galley(box_rect.min + EguiVec2::new(12.0, 7.0), galley, text_col);
        }

        // Calm bottom-left hover inspection pill (only inside hovered viewport, zero sidebar jump!)
        if response.hovered()
            && !self.ctrl.is_dragging_island()
            && !self.ctrl.is_dragging_island_marquee()
            && !self.ctrl.is_dragging_flap_marquee()
            && !self.ctrl.is_dragging_knife()
            && let Some(summary) = self.format_hover_summary()
        {
            paint_hover_pill(&clipped, rect, &summary, self.ctrl.theme == UiTheme::Dark);
        }

        (vp, response.hovered())
    }

    fn ui_shortcuts_window(&mut self, ctx: &egui::Context) {
        if !self.show_shortcuts_window {
            return;
        }
        let mut open = self.show_shortcuts_window;
        egui::Window::new("Tastenkürzel & Bedienung")
            .open(&mut open)
            .resizable(false)
            .show(ctx, |ui| {
                egui::Grid::new("shortcuts_grid")
                    .striped(true)
                    .spacing([16.0, 6.0])
                    .show(ui, |ui| {
                        for (key, desc) in [
                            ("Ctrl+O", "3D-Modell (.obj/.stl) oder .foldcraft-Projekt öffnen"),
                            (
                                "Ctrl+S",
                                "Projekt direkt speichern (überschreibt aktuelle .foldcraft-Datei)",
                            ),
                            ("Ctrl+Shift+S", "Projekt unter neuem Namen speichern…"),
                            ("Ctrl+P", "Mehrseitiges 1:1 Druck-PDF exportieren"),
                            ("Ctrl+E", "1:1 Millimeter-SVG exportieren"),
                            ("Ctrl+U", "Modell neu abwickeln"),
                            ("Ctrl+Z / Ctrl+Y", "Rückgängig / Wiederholen"),
                            (
                                "1 / 2 / 3 / 4 / 5",
                                "Werkzeug: Navigieren / Cut-Join / Insel / Laschen / Messer",
                            ),
                            (
                                "2D Hintergrund-Drag",
                                "Mehrere Inseln per Rahmen auswählen (+Shift/Ctrl = hinzufügen)",
                            ),
                            (
                                "Grüner Punkt (2D)",
                                "Ausgewählte Insel(n) frei drehen (Shift = 15°-Raster)",
                            ),
                            (
                                "Messer (Modus 5)",
                                "In 2D Schnittlinie über zu große Fläche ziehen (Shift = 15°-Raster)",
                            ),
                            ("Shift+Klick (Modus 2)", "Komplette Kanten-Schleife (Loop) trennen / verbinden"),
                            ("Shift+Klick (Modus 4)", "Ganze Naht-Kette (alle Laschen dazwischen) umschalten"),
                            ("Ctrl+Klick / 2D-Rahmen (Modus 4)", "Mehrere Klebelaschen auswählen (+Shift = hinzufügen)"),
                            ("Space / Entf (Laschen-Auswahl)", "Ausgewählte Klebelaschen auf andere Insel wechseln / ausblenden"),
                            ("Q / E", "Ausgewählte 2D-Insel(n) um ±15° drehen"),
                            ("Esc", "Drag / Auswahl abbrechen oder zurück zu Navigieren"),
                            ("Drag & Drop", ".obj, .stl oder .foldcraft direkt ins Fenster ziehen"),
                        ] {
                            ui.strong(key);
                            ui.label(desc);
                            ui.end_row();
                        }
                    });
            });
        self.show_shortcuts_window = open;
    }

    fn ui_confirm_close_window(&mut self, ctx: &egui::Context) {
        if !self.confirm_close_open {
            return;
        }
        let mut keep_open = self.confirm_close_open;
        let mut do_save_and_close = false;
        let mut do_discard_and_close = false;
        let mut do_cancel = false;

        egui::Window::new("Ungespeicherte Änderungen")
            .open(&mut keep_open)
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, egui::Vec2::ZERO)
            .show(ctx, |ui| {
                ui.label("Es gibt ungespeicherte Änderungen im aktuellen Projekt.");
                ui.label("Möchtest du vor dem Beenden speichern?");
                ui.add_space(10.0);
                ui.horizontal(|ui| {
                    if ui
                        .add(
                            egui::Button::new("Speichern & Beenden")
                                .fill(Color32::from_rgb(46, 130, 196)),
                        )
                        .clicked()
                    {
                        do_save_and_close = true;
                    }
                    if ui.button("Ohne Speichern beenden").clicked() {
                        do_discard_and_close = true;
                    }
                    if ui.button("Abbrechen").clicked() {
                        do_cancel = true;
                    }
                });
            });

        self.confirm_close_open = keep_open && !do_cancel;
        if do_save_and_close {
            self.save_project_direct();
            if !self.ctrl.is_dirty() {
                self.confirm_close_open = false;
                self.allow_close_now = true;
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            }
        } else if do_discard_and_close {
            self.ctrl.maybe_autosave_before_major_change();
            self.confirm_close_open = false;
            self.allow_close_now = true;
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
    }
}

impl eframe::App for FoldCraftApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        if ctx.input(|i| i.viewport().close_requested())
            && self.ctrl.is_dirty()
            && !self.allow_close_now
        {
            ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
            self.confirm_close_open = true;
        }
        self.sync_theme(&ctx);
        self.sync_gpu_textures(&ctx);
        self.handle_shortcuts_and_drops(&ctx);
        self.ui_shortcuts_window(&ctx);
        self.ui_confirm_close_window(&ctx);

        // 1. Poll any running background worker thread (keeps spinner rotating smoothly at 60 FPS!).
        let mut finished_job: Option<(CommandEngine, String)> = None;
        if let Some(job) = self.background_job.as_ref() {
            match job.rx.try_recv() {
                Ok(res) => finished_job = Some(res),
                Err(TryRecvError::Disconnected) => {
                    self.background_job = None;
                    self.ctrl.status_message = "Hintergrundaufgabe abgebrochen.".to_string();
                }
                Err(TryRecvError::Empty) => {}
            }
        }
        if let Some((new_engine, status_msg)) = finished_job {
            self.background_job = None;
            self.ctrl.finish_background_command(new_engine, status_msg);
            self.sync_draft_from_document();
            self.sync_gpu_textures(&ctx);
            ctx.request_repaint();
        }

        // 2. Execute deferred synchronous tasks (OpenFile / PDF exports) after 2 painted frames
        //    so Windows GPU swapchains reliably display the spinner + hourglass before blocking.
        let mut overlay_text: Option<String> = self.background_job.as_ref().map(|job| {
            let secs = job.started_at.elapsed().as_secs_f32();
            if secs >= 0.4 {
                format!("{} ({secs:.1} s)", job.label)
            } else {
                job.label.clone()
            }
        });

        if overlay_text.is_none()
            && let Some(task_label) = self.pending_task.as_ref().map(PendingTask::label)
        {
            if self.pending_task_frames >= 2 {
                self.pending_task_frames = 0;
                if let Some(task) = self.pending_task.take() {
                    self.run_pending_task(task);
                    self.sync_gpu_textures(&ctx);
                }
                ctx.request_repaint();
            } else {
                self.pending_task_frames += 1;
                overlay_text = Some(task_label.to_string());
            }
        }

        if let Some(label) = overlay_text {
            ctx.set_cursor_icon(egui::CursorIcon::Wait);
            let screen_rect = ctx.content_rect();
            let scrim = if self.ctrl.theme == UiTheme::Dark {
                Color32::from_rgba_unmultiplied(8, 12, 18, 115)
            } else {
                Color32::from_rgba_unmultiplied(235, 240, 248, 130)
            };
            egui::Area::new(egui::Id::unique("busy_progress_backdrop"))
                .order(egui::Order::Foreground)
                .fixed_pos(screen_rect.min)
                .show(&ctx, |ui| {
                    let (_id, resp) =
                        ui.allocate_exact_size(screen_rect.size(), Sense::click_and_drag());
                    ui.painter().rect_filled(resp.rect, 0.0, scrim);
                });

            let bg = if self.ctrl.theme == UiTheme::Dark {
                Color32::from_rgba_unmultiplied(20, 25, 33, 248)
            } else {
                Color32::from_rgba_unmultiplied(250, 252, 255, 250)
            };
            let border = if self.ctrl.theme == UiTheme::Dark {
                Color32::from_rgb(78, 98, 124)
            } else {
                Color32::from_rgb(175, 190, 210)
            };
            egui::Area::new(egui::Id::unique("busy_progress_overlay"))
                .order(egui::Order::Tooltip)
                .anchor(egui::Align2::CENTER_CENTER, EguiVec2::ZERO)
                .show(&ctx, |ui| {
                    egui::Frame::NONE
                        .fill(bg)
                        .stroke(egui::Stroke::new(1.5, border))
                        .corner_radius(egui::CornerRadius::same(10))
                        .inner_margin(egui::Margin::symmetric(24, 16))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.add(egui::Spinner::new().size(24.0));
                                ui.add_space(8.0);
                                ui.strong(label);
                            });
                        });
                });
            ctx.request_repaint_after(Duration::from_millis(33));
        }

        egui::Panel::top("top_bar").show(ui, |ui| {
            self.ui_top_bar(ui);
        });

        egui::Panel::bottom("status_bar").show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(&self.ctrl.status_message);
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.weak(self.ctrl.interaction.tool.hint());
                });
            });
        });

        if self.show_inspector {
            egui::Panel::right("inspector_panel")
                .resizable(true)
                .default_size(286.0)
                .min_size(240.0)
                .show(ui, |ui| {
                    let tab_frame = egui::Frame::NONE
                        .inner_margin(egui::Margin::symmetric(4, 4))
                        .stroke(egui::Stroke::NONE);
                    egui::Panel::top("inspector_tabs_bar")
                        .frame(tab_frame)
                        .show(ui, |ui| {
                            self.ui_inspector_tabs(ui);
                        });
                    egui::CentralPanel::default()
                        .frame(egui::Frame::NONE)
                        .show(ui, |ui| {
                            self.ui_inspector_body(ui);
                        });
                });
        }

        let mut hovered_3d = false;
        let mut hovered_2d = false;

        egui::CentralPanel::default()
            .frame(egui::Frame::NONE)
            .show(ui, |ui| {
                let default_left = (ui.available_width() * 0.48).max(240.0);
                let vp_bar_frame = header_bar_frame(ui);

                egui::Panel::left("viewport_3d_panel")
                    .resizable(true)
                    .default_size(default_left)
                    .min_size(220.0)
                    .frame(egui::Frame::NONE)
                    .show(ui, |ui| {
                        egui::Panel::top("vp3d_header")
                            .frame(vp_bar_frame)
                            .show(ui, |ui| {
                                self.ui_viewport_3d_header(ui);
                            });
                        egui::CentralPanel::default()
                            .frame(egui::Frame::NONE)
                            .show(ui, |ui| {
                                let (_, h3) = self.ui_viewport_3d(ui);
                                hovered_3d = h3;
                            });
                    });

                egui::CentralPanel::default()
                    .frame(egui::Frame::NONE)
                    .show(ui, |ui| {
                        egui::Panel::top("vp2d_header")
                            .frame(vp_bar_frame)
                            .show(ui, |ui| {
                                self.ui_viewport_2d_header(ui);
                            });
                        if self.has_2d_context_selection() {
                            egui::Panel::bottom("vp2d_context_bar")
                                .frame(vp_bar_frame)
                                .show(ui, |ui| {
                                    self.ui_viewport_2d_context_bar(ui);
                                });
                        }
                        egui::CentralPanel::default()
                            .frame(egui::Frame::NONE)
                            .show(ui, |ui| {
                                let (_, h2) = self.ui_viewport_2d(ui);
                                hovered_2d = h2;
                            });
                    });
            });

        if !hovered_3d
            && !hovered_2d
            && !self.ctrl.is_dragging_island()
            && !self.ctrl.is_dragging_island_marquee()
            && !self.ctrl.is_dragging_flap_marquee()
            && !self.ctrl.is_dragging_knife()
            && (self.ctrl.interaction.hovered_edge.is_some()
                || self.ctrl.interaction.hovered_face.is_some()
                || self.ctrl.interaction.hovered_island.is_some()
                || self.ctrl.interaction.hovered_rotate_handle.is_some())
        {
            self.ctrl.clear_hover();
        }
    }
}

fn header_bar_frame(ui: &egui::Ui) -> egui::Frame {
    egui::Frame::NONE
        .fill(ui.visuals().panel_fill)
        .inner_margin(egui::Margin::symmetric(8, 3))
        .stroke(egui::Stroke::new(
            1.0,
            ui.visuals().widgets.noninteractive.bg_stroke.color,
        ))
}

fn section_card(ui: &mut egui::Ui, title: &str, add_contents: impl FnOnce(&mut egui::Ui)) {
    egui::Frame::group(ui.style())
        .inner_margin(egui::Margin::symmetric(8, 6))
        .corner_radius(egui::CornerRadius::same(6))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.strong(title);
            ui.add_space(4.0);
            add_contents(ui);
        });
}

fn legend_row(ui: &mut egui::Ui, color: Color32, text: &str) {
    ui.horizontal(|ui| {
        let (rect, _) = ui.allocate_exact_size(EguiVec2::new(14.0, 10.0), Sense::hover());
        ui.painter()
            .rect_filled(rect, egui::CornerRadius::same(2), color);
        ui.label(text);
    });
}
