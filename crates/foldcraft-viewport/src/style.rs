//! Renderer-agnostic geometric primitives, colors, tool modes, and interaction state
//! shared by both the native `egui`/`wgpu` desktop app and the headless SVG previewer.

use std::collections::BTreeSet;

use foldcraft_math::{Transform2D, Vec2};

/// Active interactive tool in the FoldCraft desktop workspace.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ToolMode {
    /// Orbit/pan/zoom cameras while live 3D↔2D hover inspection stays active.
    #[default]
    Navigate,
    /// Click any edge in 3D or 2D to Cut a joined fold or Join a cut seam.
    CutJoin,
    /// Select, drag-move, and rotate unfolded 2D islands on the pattern sheet.
    MoveRotateIsland,
    /// Click any cut edge in 3D or 2D to cycle its glue flap (Side A / Side B / Off).
    EditFlaps,
    /// Drag a free straight cut line across oversized 2D island(s) to slice faces cleanly.
    KnifeCut,
}

/// Alignment and distribution modes for multi-selected 2D islands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IslandAlignMode {
    Left,
    CenterX,
    Right,
    Top,
    CenterY,
    Bottom,
    DistributeH,
    DistributeV,
}

impl IslandAlignMode {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Left => "Links ausgerichtet",
            Self::CenterX => "Horizontal zentriert",
            Self::Right => "Rechts ausgerichtet",
            Self::Top => "Oben ausgerichtet",
            Self::CenterY => "Vertikal zentriert",
            Self::Bottom => "Unten ausgerichtet",
            Self::DistributeH => "Horizontal verteilt",
            Self::DistributeV => "Vertikal verteilt",
        }
    }
}

impl ToolMode {
    pub const ALL: [Self; 5] = [
        Self::Navigate,
        Self::CutJoin,
        Self::MoveRotateIsland,
        Self::EditFlaps,
        Self::KnifeCut,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Navigate => "Navigieren (1)",
            Self::CutJoin => "Cut / Join (2)",
            Self::MoveRotateIsland => "Insel bewegen (3)",
            Self::EditFlaps => "Klebelaschen (4)",
            Self::KnifeCut => "Messer / Teilen (5)",
        }
    }

    pub const fn hint(self) -> &'static str {
        match self {
            Self::Navigate => {
                "3D: Klick=Teil auswählen · Links=Orbit · Rechts=Pan | 2D: Links-Drag auf Teil=Verschieben · Grüner Punkt=Drehen · Hintergrund-Drag=Mehrfachauswahl · Rechts=Pan"
            }
            Self::CutJoin => "Klick: Kante trennen/verbinden · Shift+Klick: ganze Kanten-Schleife (Loop) · Rechts-Drag: Kamera",
            Self::MoveRotateIsland => "2D: Links-Drag auf Insel=Verschieben · Grüner Punkt=Drehen (Shift=15°) · Hintergrund-Drag=Mehrfachauswahl · Rechts=Pan · Q/E=±15°",
            Self::EditFlaps => {
                "Klick=Lasche wechseln · Ctrl+Klick / 2D-Rahmen=Mehrfachauswahl · Space=Auswahl wechseln · Shift+Klick=Naht-Kette · Rechts=Pan"
            }
            Self::KnifeCut => {
                "2D: Linie über zu große Fläche ziehen zum Schneiden · Shift = 15°-Raster (0°/45°/90°) · Rechts-Drag = Pan · Esc = Abbrechen"
            }
        }
    }
}

/// Live hover, selection, and in-progress drag preview state synchronized between 3D and 2D.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct InteractionState {
    pub tool: ToolMode,
    /// Currently hovered 3D mesh edge ID (highlighted in both 3D and all matching 2D segments).
    pub hovered_edge: Option<usize>,
    /// Currently hovered 3D face ID (highlighted in both 3D and 2D).
    pub hovered_face: Option<usize>,
    /// Currently hovered 2D island ID.
    pub hovered_island: Option<usize>,
    /// Selected island whose green 2D rotation handle is currently hovered.
    pub hovered_rotate_handle: Option<usize>,
    /// Primary (most recently) selected 2D island ID.
    pub selected_island: Option<usize>,
    /// All currently selected 2D island IDs (supports multi-select via marquee box or Ctrl+Click).
    pub selected_islands: BTreeSet<usize>,
    /// Multi-selected cut seam edge IDs (`mesh_edge_id`) for batch flap switching.
    pub selected_flap_edges: BTreeSet<usize>,
    /// Active 2D screen-space marquee box while drag-selecting multiple flaps.
    pub marquee_rect_2d: Option<Rect2>,
    /// Active 2D screen-space marquee box while drag-selecting multiple islands.
    pub island_marquee_rect_2d: Option<Rect2>,
    /// Active 2D screen-space knife cut preview line `(start_px, end_px)` while dragging.
    pub knife_line_2d: Option<(Vec2, Vec2)>,
    /// Temporary transform override while interactively dragging/rotating a single island (legacy alias).
    pub live_island_override: Option<(usize, Transform2D)>,
    /// Temporary transform overrides for 1 or N islands during a live drag or group rotation.
    pub live_island_overrides: Vec<(usize, Transform2D)>,
}

impl InteractionState {
    /// Returns `true` if `island_id` is part of the current single or multi-island selection.
    pub fn is_island_selected(&self, island_id: usize) -> bool {
        self.selected_island == Some(island_id) || self.selected_islands.contains(&island_id)
    }

    /// Returns all currently selected island IDs in sorted order (deduplicated).
    pub fn all_selected_islands(&self) -> Vec<usize> {
        let mut set = self.selected_islands.clone();
        if let Some(primary) = self.selected_island {
            set.insert(primary);
        }
        set.into_iter().collect()
    }

    /// Resolves the effective live transform for `island_id`, applying any active drag override.
    pub fn effective_island_transform(&self, island_id: usize, base: Transform2D) -> Transform2D {
        if let Some(&(_, tr)) = self
            .live_island_overrides
            .iter()
            .find(|&&(id, _)| id == island_id)
        {
            return tr;
        }
        if let Some((id, tr)) = self.live_island_override
            && id == island_id
        {
            return tr;
        }
        base
    }
}

/// Screen-space rectangle in logical pixels (`x` right, `y` down).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rect2 {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

impl Rect2 {
    pub const fn new(x: f64, y: f64, width: f64, height: f64) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    pub fn center(self) -> Vec2 {
        Vec2::new(self.x + self.width * 0.5, self.y + self.height * 0.5)
    }

    pub fn max_x(self) -> f64 {
        self.x + self.width
    }

    pub fn max_y(self) -> f64 {
        self.y + self.height
    }

    pub fn contains(self, p: Vec2) -> bool {
        p.x >= self.x && p.x <= self.max_x() && p.y >= self.y && p.y <= self.max_y()
    }
}

/// sRGB 8-bit RGBA color.
#[must_use]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Color {
    pub r: u8,
    pub g: u8,
    pub b: u8,
    pub a: u8,
}

impl Color {
    pub const fn rgb(r: u8, g: u8, b: u8) -> Self {
        Self { r, g, b, a: 255 }
    }

    pub const fn rgba(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self { r, g, b, a }
    }

    /// Formats as `#rrggbb` hex string (ignoring alpha).
    pub fn to_hex(self) -> String {
        format!("#{:02x}{:02x}{:02x}", self.r, self.g, self.b)
    }

    /// Returns alpha in `[0.0, 1.0]`.
    pub fn alpha_f64(self) -> f64 {
        f64::from(self.a) / 255.0
    }

    /// Linearly blends `self` toward `other` by `t` in `[0.0, 1.0]`.
    pub fn blend(self, other: Self, t: f64) -> Self {
        let clamped = t.clamp(0.0, 1.0);
        let inv = 1.0 - clamped;
        Self {
            r: (f64::from(self.r) * inv + f64::from(other.r) * clamped).round() as u8,
            g: (f64::from(self.g) * inv + f64::from(other.g) * clamped).round() as u8,
            b: (f64::from(self.b) * inv + f64::from(other.b) * clamped).round() as u8,
            a: (f64::from(self.a) * inv + f64::from(other.a) * clamped).round() as u8,
        }
    }
}

/// Line dash pattern for viewport & pattern rendering.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LineStyle {
    Solid,
    /// Mountain fold (Bergfalte): long dashes.
    Dashed,
    /// Valley fold (Talfalte): dash-dot pattern.
    DashDot,
    /// Subtle dotted guide / flat seam.
    Dotted,
}

/// UI color theme preference for the desktop shell and viewports.
#[must_use]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum UiTheme {
    #[default]
    Dark,
    Light,
}

impl UiTheme {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Dark => "Dunkel (Dark)",
            Self::Light => "Hell (Light)",
        }
    }

    pub const fn toggle(self) -> Self {
        match self {
            Self::Dark => Self::Light,
            Self::Light => Self::Dark,
        }
    }

    pub const fn viewport_3d_bg(self) -> Color {
        match self {
            Self::Dark => palette::VIEWPORT_3D_BG,
            Self::Light => Color::rgb(226, 232, 240),
        }
    }

    pub const fn viewport_2d_bg(self) -> Color {
        match self {
            Self::Dark => palette::VIEWPORT_2D_BG,
            Self::Light => Color::rgb(203, 213, 225),
        }
    }

    pub const fn overlay_text_color(self) -> Color {
        match self {
            Self::Dark => Color::rgb(225, 230, 238),
            Self::Light => Color::rgb(30, 41, 59),
        }
    }
}

/// Screen-space filled triangle primitive (supports flat shading, material colors, and GPU UV textures).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DrawTriangle {
    pub points: [Vec2; 3],
    /// Flat/shaded fallback fill color (always populated for untextured & SVG rendering).
    pub fill: Color,
    /// Optional material index into `mesh.materials()` when textured.
    pub material_id: Option<usize>,
    /// Optional GPU texture coordinates (`u` right, `v` top-down `[0..1]`).
    pub uvs: Option<[Vec2; 3]>,
    /// Multiplicative vertex tint applied when sampling a GPU texture (white = neutral, shaded = lit 3D).
    pub texture_tint: Color,
    pub depth: f64,
    pub face_id: usize,
}

/// Screen-space line segment primitive.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DrawLine {
    pub p0: Vec2,
    pub p1: Vec2,
    pub color: Color,
    pub width_px: f64,
    pub style: LineStyle,
}

/// Screen-space axis-aligned rectangle primitive (used for paper sheets, margins & warnings).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DrawRect {
    pub rect: Rect2,
    pub fill: Option<Color>,
    pub stroke: Option<(Color, f64, LineStyle)>,
}

/// Screen-space filled/stroked circle primitive (used for 2D rotation handles).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DrawCircle {
    pub center: Vec2,
    pub radius_px: f64,
    pub fill: Option<Color>,
    pub stroke: Option<(Color, f64)>,
}

/// Screen-space text annotation primitive.
#[derive(Debug, Clone, PartialEq)]
pub struct DrawLabel {
    pub pos: Vec2,
    pub text: String,
    pub color: Color,
    pub size_px: f64,
    pub centered: bool,
}

/// Standard paper sheet presets (portrait dimensions in millimeters) plus Custom.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PaperPreset {
    #[default]
    A4,
    A3,
    Letter,
    Custom,
}

impl PaperPreset {
    pub const ALL: [Self; 4] = [Self::A4, Self::A3, Self::Letter, Self::Custom];

    pub const fn label(self) -> &'static str {
        match self {
            Self::A4 => "A4 (210 × 297 mm)",
            Self::A3 => "A3 (297 × 420 mm)",
            Self::Letter => "US Letter (215.9 × 279.4 mm)",
            Self::Custom => "Benutzerdefiniert (mm)",
        }
    }

    pub const fn dimensions_mm(self) -> (f64, f64) {
        match self {
            Self::A4 | Self::Custom => (210.0, 297.0),
            Self::A3 => (297.0, 420.0),
            Self::Letter => (215.9, 279.4),
        }
    }
}

/// Consistent ArtCraft-inspired dark studio color palette.
pub mod palette {
    use super::Color;

    pub const VIEWPORT_3D_BG: Color = Color::rgb(26, 29, 36);
    pub const VIEWPORT_2D_BG: Color = Color::rgb(34, 38, 46);
    pub const GRID_LINE: Color = Color::rgba(255, 255, 255, 22);
    pub const PAPER_FILL: Color = Color::rgb(252, 252, 250);
    pub const PAPER_BORDER: Color = Color::rgb(148, 163, 184);
    pub const PAPER_MARGIN: Color = Color::rgba(148, 163, 184, 140);
    pub const PAPER_SHADOW: Color = Color::rgba(0, 0, 0, 75);
    pub const ISLAND_FILL: Color = Color::rgb(241, 245, 249);
    pub const FLAP_FILL: Color = Color::rgb(232, 230, 222);
    pub const EDGE_ID_TEXT: Color = Color::rgb(71, 85, 105);
    pub const ISLAND_SELECTED_FILL: Color = Color::rgb(224, 242, 254);
    pub const ISLAND_OVERLAP_FILL: Color = Color::rgb(254, 226, 226);
    pub const ISLAND_MARGIN_FILL: Color = Color::rgb(254, 243, 199);
    pub const FACE_HOVER_FILL_2D: Color = Color::rgb(186, 230, 253);
    pub const FACE_HOVER_TINT_3D: Color = Color::rgb(56, 189, 248);
    pub const ISLAND_SELECT_TINT_3D: Color = Color::rgb(14, 165, 233);
    pub const CUT_LINE_2D: Color = Color::rgb(17, 24, 39);
    pub const CUT_LINE_3D: Color = Color::rgb(249, 115, 22);
    pub const MOUNTAIN_FOLD: Color = Color::rgb(220, 38, 38);
    pub const VALLEY_FOLD: Color = Color::rgb(37, 99, 235);
    pub const FLAT_SEAM: Color = Color::rgba(148, 163, 184, 170);
    pub const WIREFRAME_3D: Color = Color::rgba(15, 23, 42, 130);
    pub const HOVER_EDGE: Color = Color::rgb(6, 182, 212);
    pub const ACTION_CUT_PREVIEW: Color = Color::rgb(244, 63, 94);
    pub const ACTION_JOIN_PREVIEW: Color = Color::rgb(16, 185, 129);
    pub const FLAP_ARROW_ACTIVE: Color = Color::rgb(16, 185, 129);
    pub const FLAP_ARROW_SUBTLE: Color = Color::rgba(5, 150, 105, 195);
    pub const FLAP_SELECTED: Color = Color::rgb(245, 158, 11);
    pub const MARQUEE_FILL: Color = Color::rgba(245, 158, 11, 45);
    pub const ISLAND_MARQUEE_FILL: Color = Color::rgba(14, 165, 233, 40);
    pub const ROTATE_HANDLE_FILL: Color = Color::rgb(34, 220, 56);
    pub const ROTATE_HANDLE_HOVER: Color = Color::rgb(86, 250, 106);
    pub const ROTATE_HANDLE_STROKE: Color = Color::rgb(15, 23, 42);
    pub const SELECTION_BORDER: Color = Color::rgb(2, 132, 199);
    pub const OVERLAP_WARNING: Color = Color::rgb(220, 38, 38);
    pub const MARGIN_WARNING: Color = Color::rgb(217, 119, 6);
    pub const LABEL_MUTED: Color = Color::rgb(100, 116, 139);
    pub const AXIS_X: Color = Color::rgb(239, 68, 68);
    pub const AXIS_Y: Color = Color::rgb(34, 197, 94);
    pub const AXIS_Z: Color = Color::rgb(59, 130, 246);
}
