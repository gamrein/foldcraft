//! Native `eframe` desktop application shell implementing the Pepakura-style
//! Split-View workspace (textured 3D viewport left, textured 2D pattern sheet right,
//! interactive Cut/Join, 2D island move/rotate, glue flaps, Dark/Light theme,
//! `.foldcraft` project save/load, and 1:1 multi-page PDF/SVG export).

use std::path::Path;

use eframe::egui::{self, Color32, Key, Modifiers, PointerButton, Sense, Vec2 as EguiVec2};
use foldcraft_core::{
    FlapConfig, FlapSideRule, FlapStyle, IslandFlapAction, MultiFlapAction, ScaleAxis,
    UnfoldStrategy,
};
use foldcraft_math::Vec2;
use foldcraft_viewport::{
    AppController, PaperPreset, Rect2, SampleModel, ToolMode, UiTheme, palette,
};

use crate::painter::{paint_scene_2d, paint_scene_3d, rect_to_viewport, to_color32};

/// Root desktop application implementing `eframe::App`.
pub struct FoldCraftApp {
    ctrl: AppController,
    flap_draft: FlapConfig,
    custom_page_w: f64,
    custom_page_h: f64,
    custom_margin: f64,
    strategy_draft: UnfoldStrategy,
    side_rule_draft: FlapSideRule,
    max_bend_draft: f64,
    min_width_draft: f64,
    auto_align_draft: bool,
    auto_reunfold: bool,
    show_inspector: bool,
    show_shortcuts_window: bool,
    gpu_textures: Vec<Option<egui::TextureHandle>>,
    uploaded_mesh_gen: u64,
    applied_theme: Option<UiTheme>,
    last_vp_2d: Option<Rect2>,
    last_overlap_count: usize,
    last_margin_warn_count: usize,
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
            strategy_draft: cfg.strategy,
            side_rule_draft: cfg.flaps.side_rule,
            max_bend_draft: cfg.strip_max_bend_deg,
            min_width_draft: cfg.min_strip_width_mm,
            auto_align_draft: cfg.auto_align_islands,
            auto_reunfold: false,
            show_inspector: true,
            show_shortcuts_window: false,
            gpu_textures: Vec::new(),
            uploaded_mesh_gen: u64::MAX,
            applied_theme: None,
            last_vp_2d: None,
            last_overlap_count: 0,
            last_margin_warn_count: 0,
        }
    }

    fn sync_draft_from_document(&mut self) {
        let cfg = self.ctrl.document().config;
        self.flap_draft = cfg.flaps;
        self.custom_page_w = cfg.page_width_mm;
        self.custom_page_h = cfg.page_height_mm;
        self.custom_margin = cfg.page_margin_mm;
        self.strategy_draft = cfg.strategy;
        self.side_rule_draft = cfg.flaps.side_rule;
        self.max_bend_draft = cfg.strip_max_bend_deg;
        self.min_width_draft = cfg.min_strip_width_mm;
        self.auto_align_draft = cfg.auto_align_islands;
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

    fn open_recent_file(&mut self, path: &Path) {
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
                "3D-Modelle & Projekte (OBJ, STL, FoldCraft)",
                &["obj", "stl", "foldcraft", "OBJ", "STL", "FOLDCRAFT"],
            )
            .pick_file();
        if let Some(path) = picked {
            if let Err(err) = self.ctrl.open_mesh_file(&path) {
                self.ctrl.status_message = err;
            } else {
                self.sync_draft_from_document();
            }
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

    fn export_pdf_dialog(&mut self) {
        let default_name = format!("{}.pdf", self.ctrl.document().name.replace(' ', "_"));
        let picked = self
            .new_file_dialog()
            .set_title("Schnittmuster als mehrseitiges PDF exportieren (1:1 mm)")
            .set_file_name(&default_name)
            .add_filter("PDF-Dokument", &["pdf"])
            .save_file();
        if let Some(path) = picked
            && let Err(err) = self.ctrl.export_pdf_file(&path)
        {
            self.ctrl.status_message = err;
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
            self.ctrl.reunfold();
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
            }
            if ctx.input_mut(|i| i.consume_key(Modifiers::NONE, Key::Escape)) {
                if self.ctrl.is_dragging_island() {
                    self.ctrl.cancel_island_drag();
                } else if self.ctrl.is_dragging_flap_marquee() {
                    self.ctrl.cancel_flap_marquee();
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
        // Menu bar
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
                    self.ctrl.reunfold();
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
                ui.checkbox(&mut self.show_inspector, "Inspektor anzeigen");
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

            if let Some(proj_path) = self.ctrl.current_project_path.as_deref() {
                let file_name = proj_path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .map_or_else(|| proj_path.display().to_string(), str::to_string);
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.weak(format!("Projekt: {file_name}"))
                        .on_hover_text(proj_path.display().to_string());
                });
            }
        });

        ui.separator();

        // Quick toolbar with tool selector + core actions
        ui.horizontal_wrapped(|ui| {
            if ui.button("Öffnen…").clicked() {
                self.open_file_dialog();
            }
            let save_tooltip = self.ctrl.current_project_path.as_deref().map_or_else(
                || "Projekt speichern (Ctrl+S)".to_string(),
                |p| format!("Direkt speichern in:\n{} (Ctrl+S)", p.display()),
            );
            if ui
                .button("Speichern")
                .on_hover_text(save_tooltip)
                .clicked()
            {
                self.save_project_direct();
            }
            ui.menu_button("Zuletzt ▾", |ui| {
                self.render_recent_files_menu(ui);
            });
            if ui.button("PDF…").clicked() {
                self.export_pdf_dialog();
            }
            if ui.button("SVG…").clicked() {
                self.export_svg_dialog();
            }
            ui.separator();

            // Tool mode segmented buttons
            let active_tool = self.ctrl.interaction.tool;
            for tool in ToolMode::ALL {
                if ui
                    .selectable_label(active_tool == tool, tool.label())
                    .clicked()
                {
                    self.ctrl.set_tool(tool);
                }
            }

            ui.separator();
            if ui
                .add_enabled(self.ctrl.engine.can_undo(), egui::Button::new("↩ Undo"))
                .clicked()
            {
                self.ctrl.undo();
                self.sync_draft_from_document();
            }
            if ui
                .add_enabled(self.ctrl.engine.can_redo(), egui::Button::new("↪ Redo"))
                .clicked()
            {
                self.ctrl.redo();
                self.sync_draft_from_document();
            }
            if ui.button("Auto-Pack").clicked() {
                self.ctrl.auto_pack_islands();
            }

            ui.separator();
            let current_preset = self.ctrl.paper_preset;
            egui::ComboBox::from_id_salt("paper_preset_combo")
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

            ui.separator();
            let current_axis = self.ctrl.scale_axis;
            egui::ComboBox::from_id_salt("scale_axis_combo")
                .width(82.0)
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
            ui.add(
                egui::DragValue::new(&mut self.ctrl.target_height_mm)
                    .range(5.0..=2000.0)
                    .speed(1.0)
                    .suffix(" mm")
                    .max_decimals(1),
            );
            if ui.button("Skalieren").clicked() {
                let axis = self.ctrl.scale_axis;
                let dim = self.ctrl.target_height_mm;
                self.ctrl.apply_target_dimension(axis, dim);
            }

            ui.separator();
            if ui.button("3D Fit").clicked() {
                self.ctrl.fit_3d_camera();
            }
            if ui.button("2D Fit").clicked()
                && let Some(vp2d) = self.last_vp_2d
            {
                self.ctrl.fit_2d_camera(vp2d);
            }
            ui.separator();
            ui.label("3D Transparenz:");
            let mut transparency_pct = (1.0 - self.ctrl.view_3d.opacity).clamp(0.0, 1.0) * 100.0;
            if ui
                .add(
                    egui::Slider::new(&mut transparency_pct, 0.0..=100.0)
                        .suffix("%")
                        .max_decimals(0),
                )
                .on_hover_text("Transparenz des 3D-Modells (0% = deckend, 100% = durchsichtig)")
                .changed()
            {
                self.ctrl.view_3d.opacity = (1.0 - transparency_pct / 100.0).clamp(0.0, 1.0);
            }
            ui.label("Spalt:");
            let mut gap_pct = self.ctrl.view_3d.seam_gap.clamp(0.0, 1.0) * 100.0;
            if ui
                .add(
                    egui::Slider::new(&mut gap_pct, 0.0..=100.0)
                        .suffix("%")
                        .max_decimals(0),
                )
                .on_hover_text(
                    "Abstand zwischen nicht zusammenhängenden Kacheln im 3D-Modell (0% = geschlossen)",
                )
                .changed()
            {
                self.ctrl.view_3d.seam_gap = (gap_pct / 100.0).clamp(0.0, 1.0);
            }
            ui.checkbox(&mut self.ctrl.view_3d.show_dimensions, "Maße")
                .on_hover_text("3D-Bemaßungsbox mit physischen Millimeter-Maßen ein-/ausblenden");
            ui.separator();
            let theme_btn = match self.ctrl.theme {
                UiTheme::Dark => "☀ Hell",
                UiTheme::Light => "🌙 Dunkel",
            };
            if ui.button(theme_btn).clicked() {
                self.ctrl.theme = self.ctrl.theme.toggle();
            }
        });
    }

    #[allow(clippy::too_many_lines)]
    fn ui_inspector(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical().show(ui, |ui| {
            ui.heading("Inspektor");
            ui.separator();

            // Live layout warnings
            if self.last_overlap_count > 0 || self.last_margin_warn_count > 0 {
                if self.last_overlap_count > 0 {
                    ui.colored_label(
                        to_color32(palette::OVERLAP_WARNING),
                        format!("⚠ {} Insel(n) überlappen im 2D-Bogen!", self.last_overlap_count),
                    );
                }
                if self.last_margin_warn_count > 0 {
                    ui.colored_label(
                        to_color32(palette::MARGIN_WARNING),
                        format!(
                            "⚠ {} Insel(n) überschreiten den Druckrand",
                            self.last_margin_warn_count
                        ),
                    );
                }
                if ui.button("Überlappungen beheben (Auto-Pack)").clicked() {
                    self.ctrl.auto_pack_islands();
                }
                ui.separator();
            }

            let doc = self.ctrl.document();
            ui.strong(&doc.name);

            if let Some(mesh) = doc.mesh.as_ref() {
                let stats = mesh.stats();
                let size = stats.bbox.size();
                ui.add_space(4.0);
                ui.label(format!("Vertices: {}", stats.vertex_count));
                ui.label(format!("Dreiecke: {}", stats.face_count));
                ui.label(format!(
                    "Kanten: {} (Berg: {}, Tal: {}, Flach: {})",
                    stats.edge_count,
                    stats.mountain_edge_count,
                    stats.valley_edge_count,
                    stats.flat_edge_count
                ));
                ui.label(format!(
                    "Modellgröße: {:.1} × {:.1} × {:.1}",
                    size.x, size.y, size.z
                ));
            }

            if let Some(pat) = doc.pattern.as_ref() {
                ui.add_space(6.0);
                ui.separator();
                ui.strong("Abwicklung (2D)");
                ui.label(format!("Inseln (Bauteile): {}", pat.islands.len()));
                ui.label(format!("Faltkanten: {}", pat.joined_edges.len()));
                ui.label(format!(
                    "Schnittkanten: {} (manuell: {} Cut / {} Join)",
                    pat.cut_edges.len(),
                    doc.forced_cuts.len(),
                    doc.preferred_joins.len()
                ));
                ui.label(format!(
                    "Klebelaschen: {} (manuell: {})",
                    pat.total_flap_count(),
                    doc.flap_overrides.len()
                ));
                ui.label(format!(
                    "Bogenfläche: {:.1} × {:.1} mm",
                    pat.sheet_bbox.width(),
                    pat.sheet_bbox.height()
                ));
                ui.label(format!("Maßstab: {:.3} mm/Einheit", doc.config.scale));
            }

            // Productive Strip & One-Sided Flap Assistant
            ui.add_space(6.0);
            ui.separator();
            egui::CollapsingHeader::new("Streifen & Laschen-Assistent")
                .default_open(true)
                .show(ui, |ui| {
                    if ui
                        .button("⚡ Streifen + Einseitige Laschen")
                        .on_hover_text(
                            "Schaltet auf Streifen-Abwicklung + automatische Ausrichtung + einseitige Laschen (Oben)",
                        )
                        .clicked()
                    {
                        self.ctrl.apply_strip_one_side_preset();
                        self.sync_draft_from_document();
                    }

                    ui.add_space(4.0);
                    let mut trigger_auto = false;
                    ui.horizontal(|ui| {
                        ui.label("Modus:");
                        egui::ComboBox::from_id_salt("unfold_strategy_combo")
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
                    });

                    ui.horizontal(|ui| {
                        ui.label("Laschen:");
                        egui::ComboBox::from_id_salt("flap_side_rule_combo")
                            .selected_text(self.side_rule_draft.label())
                            .show_ui(ui, |ui| {
                                for rule in FlapSideRule::ALL {
                                    if ui
                                        .selectable_label(
                                            self.side_rule_draft == rule,
                                            rule.label(),
                                        )
                                        .clicked()
                                    {
                                        self.side_rule_draft = rule;
                                        trigger_auto = true;
                                    }
                                }
                            });
                    });

                    ui.horizontal(|ui| {
                        ui.label("Max. Knick:");
                        let resp = ui
                            .add(
                                egui::DragValue::new(&mut self.max_bend_draft)
                                    .range(0.0..=90.0)
                                    .speed(1.0)
                                    .suffix("°")
                                    .max_decimals(0),
                            )
                            .on_hover_text(
                                "Maximal erlaubter Knickwinkel im Streifen (kleiner = geradere Streifen, Standard 25°)",
                            );
                        if resp.drag_stopped() || resp.lost_focus() {
                            trigger_auto = true;
                        }
                    });

                    ui.horizontal(|ui| {
                        ui.label("Min. Breite:");
                        let resp = ui
                            .add(
                                egui::DragValue::new(&mut self.min_width_draft)
                                    .range(0.0..=40.0)
                                    .speed(0.5)
                                    .suffix(" mm")
                                    .max_decimals(0),
                            )
                            .on_hover_text(
                                "Fügt schmalere parallele Streifen automatisch seitlich zusammen (bei starker Biegung inkl. Knie-Teilung). 0 mm = aus, Standard 8 mm.",
                            );
                        if resp.drag_stopped() || resp.lost_focus() {
                            trigger_auto = true;
                        }
                    });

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

                    let doc_cfg = self.ctrl.document().config;
                    let has_pending_unfold = self.strategy_draft != doc_cfg.strategy
                        || self.side_rule_draft != doc_cfg.flaps.side_rule
                        || (self.max_bend_draft - doc_cfg.strip_max_bend_deg).abs() > 1e-3
                        || (self.min_width_draft - doc_cfg.min_strip_width_mm).abs() > 1e-3
                        || self.auto_align_draft != doc_cfg.auto_align_islands;

                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        let btn_label = if has_pending_unfold {
                            "🔄 Neu abwickeln *"
                        } else {
                            "🔄 Neu abwickeln"
                        };
                        let mut btn = egui::Button::new(btn_label);
                        if has_pending_unfold {
                            btn = btn.fill(egui::Color32::from_rgb(205, 115, 30));
                        }
                        let clicked = ui
                            .add(btn)
                            .on_hover_text(
                                "Startet die Abwicklung mit den eingestellten Parametern neu",
                            )
                            .clicked();
                        ui.checkbox(&mut self.auto_reunfold, "Sofort")
                            .on_hover_text(
                                "Wenn aktiv, wird nach jeder Parameter-Änderung automatisch neu abgewickelt",
                            );
                        if clicked || (self.auto_reunfold && trigger_auto && has_pending_unfold) {
                            self.ctrl.apply_unfold_settings(
                                self.strategy_draft,
                                self.side_rule_draft,
                                self.max_bend_draft,
                                self.min_width_draft,
                                self.auto_align_draft,
                            );
                            self.sync_draft_from_document();
                        }
                    });
                    if has_pending_unfold && !self.auto_reunfold {
                        ui.colored_label(
                            egui::Color32::from_rgb(220, 155, 65),
                            "Parameter geändert — 'Neu abwickeln' klicken zum Übernehmen.",
                        );
                    }
                    ui.weak("Tipp: Shift+Klick in Modus 2 = Kanten-Schleife · Modus 4 = ganze Naht-Kette");
                });

            // Materials & Textures section
            ui.add_space(6.0);
            ui.separator();
            egui::CollapsingHeader::new("Materialien & Texturen")
                .default_open(false)
                .show(ui, |ui| {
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
                        ui.weak("Kein .mtl-Material geladen (Tipp: Beispiel 'Texturierter Würfel')");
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
                        .checkbox(&mut show_tex, "Texturen anzeigen (3D/2D/Export)")
                        .changed()
                    {
                        self.ctrl.view_3d.show_textures = show_tex;
                        self.ctrl.view_2d.show_textures = show_tex;
                        self.ctrl.pdf_options.show_textures = show_tex;
                    }
                    if ui
                        .checkbox(&mut self.flap_draft.color_flaps, "Klebelaschen einfärben")
                        .changed()
                    {
                        self.ctrl.update_flap_config(self.flap_draft);
                    }
                    ui.horizontal(|ui| {
                        ui.label("Beschnitt (Bleed):");
                        ui.add(
                            egui::DragValue::new(&mut self.ctrl.pdf_options.bleed_mm)
                                .range(0.0..=5.0)
                                .speed(0.1)
                                .suffix(" mm")
                                .max_decimals(1),
                        );
                    });
                    ui.horizontal(|ui| {
                        ui.label("Textur-Auflösung:");
                        ui.add(
                            egui::DragValue::new(&mut self.ctrl.pdf_options.texture_dpi)
                                .range(72.0..=300.0)
                                .speed(5.0)
                                .suffix(" DPI")
                                .max_decimals(0),
                        );
                    });
                });

            // Glue flap (Klebelaschen) configuration
            ui.add_space(6.0);
            ui.separator();
            egui::CollapsingHeader::new("Klebelaschen (Flaps)")
                .default_open(false)
                .show(ui, |ui| {
                    let mut changed = false;
                    if ui
                        .checkbox(&mut self.flap_draft.enabled, "Klebelaschen aktiv")
                        .changed()
                    {
                        changed = true;
                    }
                    egui::ComboBox::from_id_salt("flap_style_combo")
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
                    ui.horizontal(|ui| {
                        ui.label(if self.flap_draft.dynamic_height {
                            "Max. Höhe:"
                        } else {
                            "Höhe:"
                        });
                        ui.add(
                            egui::DragValue::new(&mut self.flap_draft.width_mm)
                                .range(1.5..=25.0)
                                .speed(0.2)
                                .suffix(" mm")
                                .max_decimals(1),
                        );
                    });
                    ui.horizontal(|ui| {
                        ui.label("Winkel:");
                        ui.add(
                            egui::DragValue::new(&mut self.flap_draft.angle_deg)
                                .range(20.0..=75.0)
                                .speed(1.0)
                                .suffix("°")
                                .max_decimals(0),
                        );
                    });
                    ui.horizontal(|ui| {
                        if ui.button("Anwenden").clicked() || changed {
                            self.ctrl.update_flap_config(self.flap_draft);
                        }
                        if ui.button("Laschen Reset").clicked() {
                            self.ctrl.reset_flaps();
                        }
                    });
                    ui.checkbox(&mut self.ctrl.view_2d.show_edge_ids, "Kanten-Nummern (1, 2, …)");
                });

            // Multi-selected glue flaps batch switching panel
            let sel_flap_count = self.ctrl.interaction.selected_flap_edges.len();
            if sel_flap_count > 0 || self.ctrl.interaction.tool == ToolMode::EditFlaps {
                ui.add_space(6.0);
                ui.separator();
                if sel_flap_count > 0 {
                    ui.strong(format!("Ausgewählte Laschen ({sel_flap_count})"));
                    ui.horizontal_wrapped(|ui| {
                        if ui.button("Seite wechseln (Space)").clicked() {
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
                        if ui.button("Leeren").clicked() {
                            self.ctrl.clear_flap_selection();
                        }
                    });
                } else {
                    ui.small(
                        "Tipp: Der Pfeil in 2D zeigt von der Partnerkante zur Laschen-Kante. Ctrl+Klick (3D/2D) oder 2D-Rahmen für Mehrfachauswahl.",
                    );
                }
            }

            // Print & multi-page PDF settings
            ui.add_space(6.0);
            ui.separator();
            egui::CollapsingHeader::new("Druck & PDF-Export")
                .default_open(false)
                .show(ui, |ui| {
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
                    ui.horizontal(|ui| {
                        ui.label("Schnitt / Falte:");
                        ui.add(
                            egui::DragValue::new(&mut self.ctrl.pdf_options.cut_stroke_mm)
                                .range(0.1..=1.5)
                                .speed(0.05)
                                .suffix(" mm")
                                .max_decimals(2),
                        );
                        ui.add(
                            egui::DragValue::new(&mut self.ctrl.pdf_options.fold_stroke_mm)
                                .range(0.1..=1.2)
                                .speed(0.05)
                                .suffix(" mm")
                                .max_decimals(2),
                        );
                    });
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

                    ui.add_space(4.0);
                    ui.label("Papier & Rand (mm):");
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
                    ui.horizontal(|ui| {
                        if ui.button("Papier anwenden").clicked() {
                            self.ctrl.set_custom_paper_mm(
                                self.custom_page_w,
                                self.custom_page_h,
                                self.custom_margin,
                            );
                        }
                        if ui.button("Als PDF speichern…").clicked() {
                            self.export_pdf_dialog();
                        }
                    });
                });

            // Selected island manipulation controls
            if let Some(sel_id) = self.ctrl.interaction.selected_island {
                let rot_deg = self
                    .ctrl
                    .document()
                    .pattern
                    .as_ref()
                    .and_then(|p| p.islands.iter().find(|i| i.id == sel_id))
                    .map_or(0.0, |i| i.transform.rotation_rad.to_degrees());

                ui.add_space(6.0);
                ui.separator();
                ui.strong(format!("Ausgewählte Insel #{}", sel_id + 1));
                ui.label(format!("Drehung: {rot_deg:.1}°"));
                ui.horizontal(|ui| {
                    if ui.button("-90°").clicked() {
                        self.ctrl.rotate_selected_island_deg(-90.0);
                    }
                    if ui.button("-15°").clicked() {
                        self.ctrl.rotate_selected_island_deg(-15.0);
                    }
                    if ui.button("+15°").clicked() {
                        self.ctrl.rotate_selected_island_deg(15.0);
                    }
                    if ui.button("+90°").clicked() {
                        self.ctrl.rotate_selected_island_deg(90.0);
                    }
                });
                ui.add_space(4.0);
                ui.label("Laschen dieser Insel:");
                ui.horizontal_wrapped(|ui| {
                    if ui.button("Alle an").clicked() {
                        self.ctrl
                            .apply_island_flaps(sel_id, IslandFlapAction::AllOn);
                    }
                    if ui.button("Alle aus").clicked() {
                        self.ctrl
                            .apply_island_flaps(sel_id, IslandFlapAction::AllOff);
                    }
                    if ui.button("Umkehren").clicked() {
                        self.ctrl
                            .apply_island_flaps(sel_id, IslandFlapAction::FlipAll);
                    }
                });
                ui.horizontal_wrapped(|ui| {
                    if ui.button("Nur Oben").clicked() {
                        self.ctrl
                            .apply_island_flaps(sel_id, IslandFlapAction::OnlyTop);
                    }
                    if ui.button("Nur Unten").clicked() {
                        self.ctrl
                            .apply_island_flaps(sel_id, IslandFlapAction::OnlyBottom);
                    }
                    if ui.button("Nur Links").clicked() {
                        self.ctrl
                            .apply_island_flaps(sel_id, IslandFlapAction::OnlyLeft);
                    }
                    if ui.button("Nur Rechts").clicked() {
                        self.ctrl
                            .apply_island_flaps(sel_id, IslandFlapAction::OnlyRight);
                    }
                });
            }

            // Live hover inspection readout
            if self.ctrl.interaction.hovered_edge.is_some()
                || self.ctrl.interaction.hovered_face.is_some()
            {
                ui.add_space(6.0);
                ui.separator();
                ui.strong("Hover-Inspektion (3D↔2D)");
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
                        ui.label(format!("Kante #{eid} · Paar-ID {pid} ({state})"));
                    } else {
                        ui.label(format!("Kante #{eid}: {state}"));
                    }
                }
                if let Some(fid) = self.ctrl.interaction.hovered_face {
                    ui.label(format!("Dreieck #{fid}"));
                }
                if let Some(iid) = self.ctrl.interaction.hovered_island {
                    ui.label(format!("Bauteil-Insel #{}", iid + 1));
                }
            }

            // Interactive Undo/Redo Command History
            ui.add_space(6.0);
            ui.separator();
            egui::CollapsingHeader::new("Befehlsverlauf (Undo/Redo)")
                .default_open(false)
                .show(ui, |ui| {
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

            ui.add_space(6.0);
            ui.separator();
            egui::CollapsingHeader::new("Darstellung")
                .default_open(false)
                .show(ui, |ui| {
                    ui.strong("3D-Ansicht");
                    let mut transp = (1.0 - self.ctrl.view_3d.opacity).clamp(0.0, 1.0) * 100.0;
                    if ui
                        .add(
                            egui::Slider::new(&mut transp, 0.0..=100.0)
                                .text("Transparenz")
                                .suffix("%")
                                .max_decimals(0),
                        )
                        .changed()
                    {
                        self.ctrl.view_3d.opacity = (1.0 - transp / 100.0).clamp(0.0, 1.0);
                    }
                    let mut gap_pct = self.ctrl.view_3d.seam_gap.clamp(0.0, 1.0) * 100.0;
                    if ui
                        .add(
                            egui::Slider::new(&mut gap_pct, 0.0..=100.0)
                                .text("Kachel-Spalt")
                                .suffix("%")
                                .max_decimals(0),
                        )
                        .on_hover_text(
                            "Abstand zwischen nicht zusammenhängenden Kacheln an Schnittnähten",
                        )
                        .changed()
                    {
                        self.ctrl.view_3d.seam_gap = (gap_pct / 100.0).clamp(0.0, 1.0);
                    }
                    ui.checkbox(&mut self.ctrl.view_3d.show_dimensions, "3D Bemaßung (mm)");
                    ui.checkbox(
                        &mut self.ctrl.view_3d.show_fold_colors,
                        "Trennlinien (verbundene Kacheln)",
                    )
                    .on_hover_text(
                        "Wenn deaktiviert, werden Trennstriche zusammenhängender Kacheln nur beim Hovern gezeigt",
                    );
                    ui.checkbox(&mut self.ctrl.view_3d.show_shaded, "Schattierte Flächen");
                    ui.checkbox(&mut self.ctrl.view_3d.show_textures, "3D Texturen");
                    ui.checkbox(&mut self.ctrl.view_3d.show_wireframe, "Drahtgitter");
                    ui.checkbox(
                        &mut self.ctrl.view_3d.highlight_cut_seams,
                        "Schnittkanten hervorheben",
                    );
                    ui.checkbox(&mut self.ctrl.view_3d.show_ground_grid, "Bodenraster");
                    ui.checkbox(&mut self.ctrl.view_3d.backface_culling, "Backface Culling");

                    ui.add_space(4.0);
                    ui.strong("2D-Schnittbogen");
                    ui.checkbox(&mut self.ctrl.view_2d.show_page_grid, "Papierseiten");
                    ui.checkbox(&mut self.ctrl.view_2d.show_page_margins, "Druckränder");
                    ui.checkbox(&mut self.ctrl.view_2d.fill_islands, "Bauteile füllen");
                    ui.checkbox(&mut self.ctrl.view_2d.show_textures, "2D Texturen");
                    ui.checkbox(&mut self.ctrl.view_2d.show_flaps, "Klebelaschen anzeigen");
                    ui.checkbox(&mut self.ctrl.view_2d.show_edge_ids, "Kanten-Nummern (IDs)");
                    ui.checkbox(&mut self.ctrl.view_2d.show_island_labels, "Insel-Nummern");
                    ui.checkbox(&mut self.ctrl.view_2d.show_flat_edges, "Flache Nähte");
                });

            ui.add_space(6.0);
            ui.separator();
            ui.strong("Linienlegende");
            legend_row(ui, to_color32(palette::CUT_LINE_2D), "Schnittkante (2D)");
            legend_row(ui, to_color32(palette::CUT_LINE_3D), "Schnittnaht (3D orange)");
            legend_row(ui, to_color32(palette::MOUNTAIN_FOLD), "Bergfalte (rot gestrichelt)");
            legend_row(ui, to_color32(palette::VALLEY_FOLD), "Talfalte (blau Strich-Punkt)");
            legend_row(ui, to_color32(palette::HOVER_EDGE), "3D↔2D Hover / Partnernaht");
        });
    }

    fn ui_viewport_3d(&mut self, ui: &mut egui::Ui) -> Rect2 {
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
            self.ctrl.camera_3d.orbit(f64::from(d.x), f64::from(d.y));
        } else if response.dragged_by(PointerButton::Secondary)
            || response.dragged_by(PointerButton::Middle)
        {
            let d = response.drag_delta();
            self.ctrl
                .camera_3d
                .pan(f64::from(d.x), f64::from(d.y), vp.height);
        }
        if response.hovered() {
            let scroll = ui.ctx().input(|i| i.smooth_scroll_delta.y);
            if scroll.abs() > 0.01 {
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

        clipped.text(
            rect.min + EguiVec2::new(10.0, 10.0),
            egui::Align2::LEFT_TOP,
            format!("3D-Modell · {}", self.ctrl.interaction.tool.label()),
            egui::FontId::proportional(12.0),
            to_color32(self.ctrl.theme.overlay_text_color()),
        );

        vp
    }

    fn ui_viewport_2d(&mut self, ui: &mut egui::Ui) -> Rect2 {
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
            self.ctrl.interaction.hovered_island,
            self.ctrl.interaction.hovered_edge,
            self.ctrl.interaction.hovered_face,
            self.ctrl.interaction.selected_flap_edges.len(),
        );

        let (shift_held, ctrl_held) = ui
            .ctx()
            .input(|i| (i.modifiers.shift, i.modifiers.command || i.modifiers.ctrl));
        let pointer_pos = response
            .interact_pointer_pos()
            .or_else(|| response.hover_pos())
            .map(|p| Vec2::new(f64::from(p.x), f64::from(p.y)));
        let press_origin = ui
            .ctx()
            .input(|i| i.pointer.press_origin())
            .map(|p| Vec2::new(f64::from(p.x), f64::from(p.y)))
            .or(pointer_pos);

        // Handle direct 2D island move/rotate dragging (Navigate & MoveRotateIsland),
        // 2D marquee box selection of flaps (EditFlaps primary drag),
        // OR 2D camera panning (empty background drag / right or middle mouse button).
        let allow_island_drag = matches!(
            self.ctrl.interaction.tool,
            ToolMode::Navigate | ToolMode::MoveRotateIsland
        );
        if allow_island_drag {
            if response.drag_started_by(PointerButton::Primary)
                && let Some(start_cursor) = press_origin
            {
                let _ = self.ctrl.begin_island_drag(start_cursor, vp, shift_held);
            } else if self.ctrl.interaction.tool == ToolMode::MoveRotateIsland
                && response.drag_started_by(PointerButton::Secondary)
                && let Some(start_cursor) = press_origin
            {
                let _ = self.ctrl.begin_island_drag(start_cursor, vp, true);
            }

            if self.ctrl.is_dragging_island() {
                if let Some(cursor) = pointer_pos {
                    self.ctrl.update_island_drag(cursor, vp);
                }
                if response.drag_stopped() {
                    self.ctrl.commit_island_drag();
                }
            } else if response.dragged() {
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
                if response.drag_stopped() {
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
                && !self.ctrl.is_dragging_flap_marquee()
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
        {
            self.ctrl.fit_2d_camera(vp);
        }

        if allow_island_drag {
            if self.ctrl.is_dragging_island() {
                ui.ctx()
                    .output_mut(|o| o.cursor_icon = egui::CursorIcon::Grabbing);
            } else if response.hovered() && self.ctrl.interaction.hovered_island.is_some() {
                ui.ctx()
                    .output_mut(|o| o.cursor_icon = egui::CursorIcon::Grab);
            }
        } else if self.ctrl.interaction.tool == ToolMode::EditFlaps
            && self.ctrl.is_dragging_flap_marquee()
        {
            ui.ctx()
                .output_mut(|o| o.cursor_icon = egui::CursorIcon::Crosshair);
        }

        // Request an immediate repaint so the 3D viewport (painted earlier in this frame)
        // updates its synchronized highlight/selection without waiting for another mouse event.
        if (
            self.ctrl.interaction.selected_island,
            self.ctrl.interaction.hovered_island,
            self.ctrl.interaction.hovered_edge,
            self.ctrl.interaction.hovered_face,
            self.ctrl.interaction.selected_flap_edges.len(),
        ) != prev_sync
        {
            ui.ctx().request_repaint();
        }

        let scene_2d = self.ctrl.build_scene_2d_for_viewport(vp);
        self.last_overlap_count = scene_2d.overlapping_islands.len();
        self.last_margin_warn_count = scene_2d.out_of_margin_islands.len();

        let clipped = painter.with_clip_rect(rect);
        paint_scene_2d(&clipped, &scene_2d, &self.gpu_textures);

        clipped.text(
            rect.min + EguiVec2::new(10.0, 10.0),
            egui::Align2::LEFT_TOP,
            format!(
                "2D-Schnittbogen ({}×{} Seiten · {:.0}%)",
                scene_2d.page_cols,
                scene_2d.page_rows,
                self.ctrl.camera_2d.pixels_per_mm * 26.458
            ),
            egui::FontId::proportional(12.0),
            to_color32(self.ctrl.theme.overlay_text_color()),
        );

        // Live top-right warning badge in 2D viewport
        if self.last_overlap_count > 0 {
            clipped.text(
                egui::pos2(rect.max.x - 10.0, rect.min.y + 10.0),
                egui::Align2::RIGHT_TOP,
                format!("⚠ {} Überlappung(en)", self.last_overlap_count),
                egui::FontId::proportional(12.0),
                to_color32(palette::OVERLAP_WARNING),
            );
        } else if self.last_margin_warn_count > 0 {
            clipped.text(
                egui::pos2(rect.max.x - 10.0, rect.min.y + 10.0),
                egui::Align2::RIGHT_TOP,
                format!("⚠ {} Insel(n) am Rand", self.last_margin_warn_count),
                egui::FontId::proportional(12.0),
                to_color32(palette::MARGIN_WARNING),
            );
        }

        vp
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
                            ("Ctrl+S", "Projekt direkt speichern (überschreibt aktuelle .foldcraft-Datei)"),
                            ("Ctrl+Shift+S", "Projekt unter neuem Namen speichern…"),
                            ("Ctrl+P", "Mehrseitiges 1:1 Druck-PDF exportieren"),
                            ("Ctrl+E", "1:1 Millimeter-SVG exportieren"),
                            ("Ctrl+U", "Modell neu abwickeln"),
                            ("Ctrl+Z / Ctrl+Y", "Rückgängig / Wiederholen"),
                            ("1 / 2 / 3 / 4", "Werkzeug: Navigieren / Cut-Join / Insel / Laschen"),
                            ("Shift+Klick (Modus 2)", "Komplette Kanten-Schleife (Loop) trennen / verbinden"),
                            ("Shift+Klick (Modus 4)", "Ganze Naht-Kette (alle Laschen dazwischen) umschalten"),
                            ("Ctrl+Klick / 2D-Rahmen (Modus 4)", "Mehrere Klebelaschen auswählen (+Shift = hinzufügen)"),
                            ("Space / Entf (Laschen-Auswahl)", "Ausgewählte Klebelaschen auf andere Insel wechseln / ausblenden"),
                            ("Q / E", "Ausgewählte 2D-Insel um ±15° drehen"),
                            ("Shift+Drag / Rechts-Drag", "Insel im 2D-Bogen frei drehen (Modus 3)"),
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
}

impl eframe::App for FoldCraftApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.sync_theme(&ctx);
        self.sync_gpu_textures(&ctx);
        self.handle_shortcuts_and_drops(&ctx);
        self.ui_shortcuts_window(&ctx);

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
                .default_size(276.0)
                .min_size(220.0)
                .show(ui, |ui| {
                    self.ui_inspector(ui);
                });
        }

        egui::CentralPanel::default()
            .frame(egui::Frame::NONE)
            .show(ui, |ui| {
                let default_left = (ui.available_width() * 0.48).max(240.0);
                egui::Panel::left("viewport_3d_panel")
                    .resizable(true)
                    .default_size(default_left)
                    .min_size(200.0)
                    .frame(egui::Frame::NONE)
                    .show(ui, |ui| {
                        let _ = self.ui_viewport_3d(ui);
                    });

                egui::CentralPanel::default()
                    .frame(egui::Frame::NONE)
                    .show(ui, |ui| {
                        let _ = self.ui_viewport_2d(ui);
                    });
            });
    }
}

fn legend_row(ui: &mut egui::Ui, color: Color32, text: &str) {
    ui.horizontal(|ui| {
        let (rect, _) = ui.allocate_exact_size(egui::vec2(14.0, 10.0), Sense::hover());
        ui.painter()
            .rect_filled(rect, egui::CornerRadius::same(2), color);
        ui.label(text);
    });
}
