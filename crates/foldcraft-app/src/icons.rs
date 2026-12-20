//! Crisp, theme-aware vector icons and compact toolbar/tab button widgets
//! drawn directly via `egui::Painter` (zero external assets or font dependencies).

use std::f32::consts::PI;

use eframe::egui::{
    self, Align2, Color32, CornerRadius, FontId, Pos2, Rect, Response, Sense, Stroke, StrokeKind,
    Vec2,
};

/// Geometric UI icons rendered with crisp anti-aliased strokes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Icon {
    Open,
    Save,
    Export,
    Undo,
    Redo,
    AutoPack,
    Reunfold,
    Navigate,
    CutJoin,
    MoveIsland,
    EditFlaps,
    Knife,
    FitView,
    Sun,
    Moon,
    Sidebar,
    TabUnfold,
    TabView,
    TabPrint,
    Warning,
    RotateLeft,
    RotateRight,
    Swap,
    Close,
}

/// Paints a crisp vector `icon` scaled cleanly inside `rect`.
#[allow(clippy::too_many_lines)]
pub fn paint_icon(painter: &egui::Painter, rect: Rect, icon: Icon, color: Color32) {
    let w = rect.width();
    let h = rect.height();
    let p = |u: f32, v: f32| Pos2::new(rect.min.x + u * w, rect.min.y + v * h);
    let sw = (w * 0.115).clamp(1.2, 1.9);
    let stroke = Stroke::new(sw, color);
    let thin = Stroke::new((sw * 0.85).max(1.0), color);

    match icon {
        Icon::Open => {
            // Folder outline
            let pts = [
                p(0.10, 0.24),
                p(0.42, 0.24),
                p(0.52, 0.35),
                p(0.90, 0.35),
                p(0.90, 0.82),
                p(0.10, 0.82),
                p(0.10, 0.24),
            ];
            for seg in pts.windows(2) {
                painter.line_segment([seg[0], seg[1]], stroke);
            }
        }
        Icon::Save => {
            // Floppy disk
            let outer = Rect::from_min_max(p(0.14, 0.12), p(0.86, 0.88));
            painter.rect_stroke(outer, CornerRadius::same(2), stroke, StrokeKind::Inside);
            // Top label recess
            let top = Rect::from_min_max(p(0.28, 0.12), p(0.70, 0.42));
            painter.rect_stroke(top, CornerRadius::ZERO, thin, StrokeKind::Inside);
            // Bottom shutter
            let bot = Rect::from_min_max(p(0.28, 0.56), p(0.72, 0.88));
            painter.rect_stroke(bot, CornerRadius::ZERO, thin, StrokeKind::Inside);
        }
        Icon::Export => {
            // Sheet + outward top-right arrow
            painter.line_segment([p(0.55, 0.18), p(0.16, 0.18)], stroke);
            painter.line_segment([p(0.16, 0.18), p(0.16, 0.84)], stroke);
            painter.line_segment([p(0.16, 0.84), p(0.82, 0.84)], stroke);
            painter.line_segment([p(0.82, 0.84), p(0.82, 0.48)], stroke);
            painter.line_segment([p(0.46, 0.54), p(0.84, 0.16)], stroke);
            painter.line_segment([p(0.60, 0.16), p(0.84, 0.16)], stroke);
            painter.line_segment([p(0.84, 0.16), p(0.84, 0.40)], stroke);
        }
        Icon::Undo => {
            // Left arrow + curved tail
            painter.line_segment([p(0.16, 0.40), p(0.36, 0.22)], stroke);
            painter.line_segment([p(0.16, 0.40), p(0.36, 0.58)], stroke);
            painter.line_segment([p(0.18, 0.40), p(0.66, 0.40)], stroke);
            paint_arc(painter, p(0.66, 0.60), w * 0.20, -PI * 0.5, PI * 0.5, stroke);
            painter.line_segment([p(0.66, 0.80), p(0.34, 0.80)], stroke);
        }
        Icon::Redo => {
            // Right arrow + curved tail
            painter.line_segment([p(0.84, 0.40), p(0.64, 0.22)], stroke);
            painter.line_segment([p(0.84, 0.40), p(0.64, 0.58)], stroke);
            painter.line_segment([p(0.82, 0.40), p(0.34, 0.40)], stroke);
            paint_arc(painter, p(0.34, 0.60), w * 0.20, PI * 0.5, PI * 1.5, stroke);
            painter.line_segment([p(0.34, 0.80), p(0.66, 0.80)], stroke);
        }
        Icon::AutoPack => {
            // 4 neatly packed grid tiles
            let tiles = [
                (p(0.12, 0.12), p(0.56, 0.46)),
                (p(0.62, 0.12), p(0.88, 0.46)),
                (p(0.12, 0.54), p(0.40, 0.88)),
                (p(0.46, 0.54), p(0.88, 0.88)),
            ];
            for (a, b) in tiles {
                painter.rect_stroke(
                    Rect::from_min_max(a, b),
                    CornerRadius::same(1),
                    thin,
                    StrokeKind::Inside,
                );
            }
        }
        Icon::Reunfold => {
            // Refresh / re-unfold circular arrows
            let c = p(0.50, 0.50);
            let r = w * 0.34;
            paint_arc(painter, c, r, -PI * 0.85, PI * 0.12, stroke);
            paint_arc(painter, c, r, PI * 0.15, PI * 1.12, stroke);
            // Top-right arrowhead
            painter.line_segment([p(0.82, 0.22), p(0.84, 0.44)], stroke);
            painter.line_segment([p(0.62, 0.42), p(0.84, 0.44)], stroke);
            // Bottom-left arrowhead
            painter.line_segment([p(0.18, 0.78), p(0.16, 0.56)], stroke);
            painter.line_segment([p(0.38, 0.58), p(0.16, 0.56)], stroke);
        }
        Icon::Navigate => {
            // Crisp cursor arrow
            let pts = [
                p(0.22, 0.14),
                p(0.22, 0.82),
                p(0.40, 0.64),
                p(0.54, 0.88),
                p(0.64, 0.83),
                p(0.50, 0.59),
                p(0.76, 0.59),
                p(0.22, 0.14),
            ];
            for seg in pts.windows(2) {
                painter.line_segment([seg[0], seg[1]], thin);
            }
        }
        Icon::CutJoin => {
            // Scissors
            painter.circle_stroke(p(0.28, 0.72), w * 0.14, stroke);
            painter.circle_stroke(p(0.72, 0.72), w * 0.14, stroke);
            painter.line_segment([p(0.36, 0.60), p(0.74, 0.16)], stroke);
            painter.line_segment([p(0.64, 0.60), p(0.26, 0.16)], stroke);
        }
        Icon::MoveIsland => {
            // 4-way move arrows
            painter.line_segment([p(0.50, 0.12), p(0.50, 0.88)], stroke);
            painter.line_segment([p(0.12, 0.50), p(0.88, 0.50)], stroke);
            // Top
            painter.line_segment([p(0.50, 0.12), p(0.36, 0.26)], thin);
            painter.line_segment([p(0.50, 0.12), p(0.64, 0.26)], thin);
            // Bottom
            painter.line_segment([p(0.50, 0.88), p(0.36, 0.74)], thin);
            painter.line_segment([p(0.50, 0.88), p(0.64, 0.74)], thin);
            // Left
            painter.line_segment([p(0.12, 0.50), p(0.26, 0.36)], thin);
            painter.line_segment([p(0.12, 0.50), p(0.26, 0.64)], thin);
            // Right
            painter.line_segment([p(0.88, 0.50), p(0.74, 0.36)], thin);
            painter.line_segment([p(0.88, 0.50), p(0.74, 0.64)], thin);
        }
        Icon::EditFlaps => {
            // Seam base line + trapezoid glue flap
            painter.line_segment([p(0.10, 0.74), p(0.90, 0.74)], stroke);
            painter.line_segment([p(0.18, 0.74), p(0.32, 0.28)], stroke);
            painter.line_segment([p(0.32, 0.28), p(0.68, 0.28)], stroke);
            painter.line_segment([p(0.68, 0.28), p(0.82, 0.74)], stroke);
        }
        Icon::Knife => {
            // Craft knife / scalpel blade cutting across a dotted cut line
            let pts = [
                p(0.14, 0.86),
                p(0.36, 0.50),
                p(0.74, 0.12),
                p(0.88, 0.26),
                p(0.50, 0.64),
                p(0.14, 0.86),
            ];
            for seg in pts.windows(2) {
                painter.line_segment([seg[0], seg[1]], stroke);
            }
            // Handle-blade seam + short cut line
            painter.line_segment([p(0.46, 0.40), p(0.60, 0.54)], thin);
            painter.line_segment([p(0.64, 0.86), p(0.88, 0.86)], thin);
        }
        Icon::FitView => {
            // 4 corner framing brackets
            let c = 0.14;
            let k = 0.36;
            // TL
            painter.line_segment([p(c, k), p(c, c)], stroke);
            painter.line_segment([p(c, c), p(k, c)], stroke);
            // TR
            painter.line_segment([p(1.0 - k, c), p(1.0 - c, c)], stroke);
            painter.line_segment([p(1.0 - c, c), p(1.0 - c, k)], stroke);
            // BL
            painter.line_segment([p(c, 1.0 - k), p(c, 1.0 - c)], stroke);
            painter.line_segment([p(c, 1.0 - c), p(k, 1.0 - c)], stroke);
            // BR
            painter.line_segment([p(1.0 - k, 1.0 - c), p(1.0 - c, 1.0 - c)], stroke);
            painter.line_segment([p(1.0 - c, 1.0 - c), p(1.0 - c, 1.0 - k)], stroke);
        }
        Icon::Sun => {
            let c = p(0.50, 0.50);
            painter.circle_stroke(c, w * 0.20, stroke);
            for i in 0..8 {
                let a = (i as f32) * PI * 0.25;
                let (s, cs) = a.sin_cos();
                let p0 = Pos2::new(c.x + cs * w * 0.30, c.y + s * h * 0.30);
                let p1 = Pos2::new(c.x + cs * w * 0.43, c.y + s * h * 0.43);
                painter.line_segment([p0, p1], thin);
            }
        }
        Icon::Moon => {
            let c = p(0.50, 0.50);
            paint_arc(painter, c, w * 0.34, PI * 0.20, PI * 1.65, stroke);
            paint_arc(painter, p(0.64, 0.42), w * 0.26, PI * 0.55, PI * 1.38, stroke);
        }
        Icon::Sidebar => {
            let outer = Rect::from_min_max(p(0.12, 0.16), p(0.88, 0.84));
            painter.rect_stroke(outer, CornerRadius::same(2), stroke, StrokeKind::Inside);
            painter.line_segment([p(0.62, 0.16), p(0.62, 0.84)], stroke);
        }
        Icon::TabUnfold => {
            // Folded paper strip (3 panels)
            let pts = [
                p(0.12, 0.24),
                p(0.38, 0.16),
                p(0.62, 0.26),
                p(0.88, 0.18),
                p(0.88, 0.76),
                p(0.62, 0.84),
                p(0.38, 0.74),
                p(0.12, 0.82),
                p(0.12, 0.24),
            ];
            for seg in pts.windows(2) {
                painter.line_segment([seg[0], seg[1]], thin);
            }
            painter.line_segment([p(0.38, 0.16), p(0.38, 0.74)], thin);
            painter.line_segment([p(0.62, 0.26), p(0.62, 0.84)], thin);
        }
        Icon::TabView => {
            // Eye outline + pupil
            let top = [p(0.10, 0.50), p(0.30, 0.26), p(0.70, 0.26), p(0.90, 0.50)];
            let bot = [p(0.10, 0.50), p(0.30, 0.74), p(0.70, 0.74), p(0.90, 0.50)];
            for seg in top.windows(2) {
                painter.line_segment([seg[0], seg[1]], stroke);
            }
            for seg in bot.windows(2) {
                painter.line_segment([seg[0], seg[1]], stroke);
            }
            painter.circle_filled(p(0.50, 0.50), w * 0.13, color);
        }
        Icon::TabPrint => {
            // Printer silhouette
            painter.rect_stroke(
                Rect::from_min_max(p(0.28, 0.12), p(0.72, 0.36)),
                CornerRadius::ZERO,
                thin,
                StrokeKind::Inside,
            );
            painter.rect_stroke(
                Rect::from_min_max(p(0.12, 0.34), p(0.88, 0.68)),
                CornerRadius::same(2),
                stroke,
                StrokeKind::Inside,
            );
            painter.rect_stroke(
                Rect::from_min_max(p(0.28, 0.58), p(0.72, 0.88)),
                CornerRadius::ZERO,
                thin,
                StrokeKind::Inside,
            );
        }
        Icon::Warning => {
            // Warning triangle + exclamation mark
            painter.line_segment([p(0.50, 0.14), p(0.88, 0.84)], stroke);
            painter.line_segment([p(0.88, 0.84), p(0.12, 0.84)], stroke);
            painter.line_segment([p(0.12, 0.84), p(0.50, 0.14)], stroke);
            painter.line_segment([p(0.50, 0.38), p(0.50, 0.62)], stroke);
            painter.circle_filled(p(0.50, 0.74), (w * 0.065).max(1.0), color);
        }
        Icon::RotateLeft => {
            let c = p(0.52, 0.54);
            paint_arc(painter, c, w * 0.30, -PI * 0.80, PI * 0.75, stroke);
            painter.line_segment([p(0.22, 0.24), p(0.24, 0.46)], stroke);
            painter.line_segment([p(0.44, 0.42), p(0.24, 0.46)], stroke);
        }
        Icon::RotateRight => {
            let c = p(0.48, 0.54);
            paint_arc(painter, c, w * 0.30, -PI * 1.75, -PI * 0.20, stroke);
            painter.line_segment([p(0.78, 0.24), p(0.76, 0.46)], stroke);
            painter.line_segment([p(0.56, 0.42), p(0.76, 0.46)], stroke);
        }
        Icon::Swap => {
            // Double horizontal opposing arrows
            painter.line_segment([p(0.14, 0.34), p(0.86, 0.34)], stroke);
            painter.line_segment([p(0.68, 0.18), p(0.86, 0.34)], thin);
            painter.line_segment([p(0.68, 0.50), p(0.86, 0.34)], thin);
            painter.line_segment([p(0.86, 0.66), p(0.14, 0.66)], stroke);
            painter.line_segment([p(0.32, 0.50), p(0.14, 0.66)], thin);
            painter.line_segment([p(0.32, 0.82), p(0.14, 0.66)], thin);
        }
        Icon::Close => {
            painter.line_segment([p(0.22, 0.22), p(0.78, 0.78)], stroke);
            painter.line_segment([p(0.78, 0.22), p(0.22, 0.78)], stroke);
        }
    }
}

fn paint_arc(
    painter: &egui::Painter,
    center: Pos2,
    radius: f32,
    start_rad: f32,
    end_rad: f32,
    stroke: Stroke,
) {
    let steps = 10;
    let mut prev = Pos2::new(
        center.x + radius * start_rad.cos(),
        center.y + radius * start_rad.sin(),
    );
    for i in 1..=steps {
        let t = (i as f32) / (steps as f32);
        let a = start_rad + (end_rad - start_rad) * t;
        let next = Pos2::new(center.x + radius * a.cos(), center.y + radius * a.sin());
        painter.line_segment([prev, next], stroke);
        prev = next;
    }
}

/// Renders a compact toolbar button with a vector icon and optional text label.
pub fn icon_button(
    ui: &mut egui::Ui,
    icon: Icon,
    label: Option<&str>,
    enabled: bool,
    tooltip: &str,
) -> Response {
    icon_styled_button(ui, icon, label, false, enabled, None, tooltip)
}

/// Renders a highlighted action button (optional custom accent fill, e.g. pending re-unfold).
pub fn icon_accent_button(
    ui: &mut egui::Ui,
    icon: Icon,
    label: &str,
    accent_bg: Option<Color32>,
    tooltip: &str,
) -> Response {
    icon_styled_button(ui, icon, Some(label), false, true, accent_bg, tooltip)
}

/// Renders a selectable tool/toggle button with icon + label.
pub fn icon_selectable(
    ui: &mut egui::Ui,
    icon: Icon,
    label: &str,
    selected: bool,
    tooltip: &str,
) -> Response {
    icon_styled_button(ui, icon, Some(label), selected, true, None, tooltip)
}

fn icon_styled_button(
    ui: &mut egui::Ui,
    icon: Icon,
    label: Option<&str>,
    selected: bool,
    enabled: bool,
    accent_bg: Option<Color32>,
    tooltip: &str,
) -> Response {
    let icon_size = 14.0_f32;
    let pad_x = 7.0_f32;
    let gap = 5.0_f32;
    let height = 24.0_f32;
    let font_id = FontId::proportional(12.5);

    let galley = label.map(|text| {
        ui.painter()
            .layout_no_wrap(text.to_string(), font_id.clone(), Color32::WHITE)
    });
    let text_w = galley.as_ref().map_or(0.0, |g| g.size().x);
    let width = if text_w > 0.0 {
        pad_x + icon_size + gap + text_w + pad_x
    } else {
        icon_size + 10.0
    };

    let sense = if enabled {
        Sense::click()
    } else {
        Sense::hover()
    };
    let (rect, response) = ui.allocate_exact_size(Vec2::new(width, height), sense);

    if ui.is_rect_visible(rect) {
        let visuals = ui.style().interact_selectable(&response, selected);
        let (bg, border, fg) = if !enabled {
            (
                Color32::TRANSPARENT,
                Stroke::NONE,
                ui.visuals().weak_text_color(),
            )
        } else if let Some(accent) = accent_bg {
            let fill = if response.hovered() {
                Color32::from_rgb(
                    accent.r().saturating_add(18),
                    accent.g().saturating_add(18),
                    accent.b().saturating_add(18),
                )
            } else {
                accent
            };
            (fill, Stroke::new(1.0, fill), Color32::WHITE)
        } else if selected {
            (
                ui.visuals().selection.bg_fill,
                ui.visuals().selection.stroke,
                ui.visuals().selection.stroke.color,
            )
        } else if response.hovered() || response.is_pointer_button_down_on() {
            (visuals.bg_fill, visuals.bg_stroke, visuals.text_color())
        } else {
            (
                ui.visuals().widgets.inactive.weak_bg_fill,
                Stroke::NONE,
                visuals.text_color(),
            )
        };

        let radius = CornerRadius::same(4);
        if bg != Color32::TRANSPARENT {
            ui.painter().rect_filled(rect, radius, bg);
        }
        if border != Stroke::NONE {
            ui.painter()
                .rect_stroke(rect, radius, border, StrokeKind::Inside);
        }

        let icon_x = if text_w > 0.0 {
            rect.min.x + pad_x
        } else {
            rect.center().x - icon_size * 0.5
        };
        let icon_rect = Rect::from_min_size(
            Pos2::new(icon_x, rect.center().y - icon_size * 0.5),
            Vec2::splat(icon_size),
        );
        paint_icon(ui.painter(), icon_rect, icon, fg);

        if let Some(text) = label {
            ui.painter().text(
                Pos2::new(icon_rect.max.x + gap, rect.center().y),
                Align2::LEFT_CENTER,
                text,
                font_id,
                fg,
            );
        }
    }

    if tooltip.is_empty() {
        response
    } else {
        response.on_hover_text(tooltip)
    }
}

/// Renders a full-width sidebar tab button with icon + label and active bottom accent bar.
pub fn icon_tab(
    ui: &mut egui::Ui,
    icon: Icon,
    label: &str,
    selected: bool,
    width: f32,
) -> Response {
    let height = 28.0_f32;
    let (rect, response) = ui.allocate_exact_size(Vec2::new(width.max(48.0), height), Sense::click());

    if ui.is_rect_visible(rect) {
        let visuals = ui.style().interact_selectable(&response, selected);
        let bg = if selected {
            ui.visuals().widgets.active.weak_bg_fill
        } else if response.hovered() {
            ui.visuals().widgets.hovered.weak_bg_fill
        } else {
            Color32::TRANSPARENT
        };
        let fg = if selected {
            ui.visuals().strong_text_color()
        } else {
            visuals.text_color()
        };

        ui.painter().rect_filled(rect, CornerRadius::same(4), bg);
        if selected {
            let accent = ui.visuals().selection.bg_fill;
            let bar = Rect::from_min_max(
                Pos2::new(rect.min.x + 4.0, rect.max.y - 2.0),
                Pos2::new(rect.max.x - 4.0, rect.max.y),
            );
            ui.painter().rect_filled(bar, CornerRadius::same(1), accent);
        }

        let font_id = FontId::proportional(12.0);
        let galley = ui
            .painter()
            .layout_no_wrap(label.to_string(), font_id.clone(), fg);
        let icon_sz = 13.0_f32;
        let gap = 4.0_f32;
        let total_w = icon_sz + gap + galley.size().x;
        let start_x = rect.center().x - total_w * 0.5;
        let icon_rect = Rect::from_min_size(
            Pos2::new(start_x, rect.center().y - icon_sz * 0.5),
            Vec2::splat(icon_sz),
        );
        paint_icon(ui.painter(), icon_rect, icon, fg);
        ui.painter().text(
            Pos2::new(icon_rect.max.x + gap, rect.center().y),
            Align2::LEFT_CENTER,
            label,
            font_id,
            fg,
        );
    }

    response
}

/// Paints a calm, semi-transparent hover inspection HUD pill in the bottom-left viewport corner.
pub fn paint_hover_pill(
    painter: &egui::Painter,
    viewport_rect: Rect,
    text: &str,
    dark_theme: bool,
) {
    let font_id = FontId::proportional(11.5);
    let fg = if dark_theme {
        Color32::from_rgb(232, 238, 246)
    } else {
        Color32::from_rgb(24, 34, 48)
    };
    let bg = if dark_theme {
        Color32::from_rgba_unmultiplied(18, 24, 34, 215)
    } else {
        Color32::from_rgba_unmultiplied(248, 250, 252, 230)
    };
    let border = if dark_theme {
        Color32::from_rgba_unmultiplied(120, 145, 178, 110)
    } else {
        Color32::from_rgba_unmultiplied(100, 116, 139, 120)
    };

    let galley = painter.layout_no_wrap(text.to_string(), font_id.clone(), fg);
    let pad = Vec2::new(9.0, 5.0);
    let pill_size = galley.size() + pad * 2.0;
    let margin = 10.0;
    let pill_rect = Rect::from_min_size(
        Pos2::new(
            viewport_rect.min.x + margin,
            viewport_rect.max.y - margin - pill_size.y,
        ),
        pill_size,
    );

    let radius = CornerRadius::same(6);
    painter.rect_filled(pill_rect, radius, bg);
    painter.rect_stroke(pill_rect, radius, Stroke::new(1.0, border), StrokeKind::Inside);
    painter.text(
        Pos2::new(pill_rect.min.x + pad.x, pill_rect.center().y),
        Align2::LEFT_CENTER,
        text,
        font_id,
        fg,
    );
}
