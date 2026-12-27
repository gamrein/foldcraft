//! Pure-Rust printable PDF assembly-guide exporter (`Bauanleitung`) for FoldCraft.
//!
//! Generates crisp, colored, vector-based A4 PDF booklets with:
//! - Cover / overview page with dual 3D isometric renders, dimensions, difficulty & legend
//! - Optional parts index (`T1..TN`) with print-sheet page references
//! - Configurable step-by-step grid pages (1, 2, 4, 6, or 8 steps per page; default 4)
//!   pairing a depth-sorted 3D ghost+highlight view with a 2D part mini-preview,
//!   mountain/valley fold lines, glue arrow, and active `pair_id` seam numbers.
//!
//! Zero external crates and zero `unsafe` code.

use std::collections::{BTreeSet, HashMap};
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use foldcraft_core::{
    AssemblyPlan, AssemblyStep, Mesh, PatternEdgeKind, UnfoldConfig, UnfoldedIsland,
    UnfoldedPattern, build_assembly_plan,
};
use foldcraft_math::{Transform2D, Vec2, Vec3};

use crate::IoError;
use crate::pdf::{assemble_pdf_document, escape_pdf_string};
use crate::texture_bake::{BakedIslandImage, bake_island_texture};

const PT_PER_MM: f64 = 72.0 / 25.4;
const A4_W_MM: f64 = 210.0;
const A4_H_MM: f64 = 297.0;
const MARGIN_MM: f64 = 12.0;
/// Resolution used when baking subtle 2D mini-preview textures (kept light for fast PDFs).
const GUIDE_TEX_DPI: f64 = 72.0;
/// Opacity of subtle guide textures blended over white paper (`0.40` keeps fold lines crisp).
const GUIDE_TEX_OPACITY: f64 = 0.40;

/// Options controlling the generated PDF assembly guide.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GuidePdfOptions {
    /// Number of assembly steps rendered per A4 page (`1`, `2`, `4`, `6`, or `8`). Default: `4`.
    pub steps_per_page: usize,
    /// Include a numbered parts overview page (`T1..TN` with cut-sheet page numbers).
    pub include_parts_index: bool,
    /// Use full color shading (always `true` by default; `false` renders grayscale/toner-saver).
    pub colored: bool,
    /// Print a subtle, lightened 2D texture onto island previews (default: `false`).
    pub show_textures: bool,
    /// Print CAD / Blender component names alongside `T1..TN` when available (default: `true`).
    pub show_component_names: bool,
}

impl Default for GuidePdfOptions {
    fn default() -> Self {
        Self {
            steps_per_page: 4,
            include_parts_index: true,
            colored: true,
            show_textures: false,
            show_component_names: true,
        }
    }
}

/// Summary returned after writing or building a PDF assembly guide.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GuidePdfSummary {
    pub page_count: usize,
    pub step_count: usize,
    pub steps_per_page: usize,
    pub byte_len: usize,
}

#[derive(Clone, Copy)]
struct RectPt {
    x: f64,
    y: f64,
    w: f64,
    h: f64,
}

#[derive(Clone, Copy)]
struct Rgb {
    r: f64,
    g: f64,
    b: f64,
}

impl Rgb {
    const fn new(r: f64, g: f64, b: f64) -> Self {
        Self { r, g, b }
    }

    fn shade(self, factor: f64) -> Self {
        Self {
            r: (self.r * factor).clamp(0.0, 1.0),
            g: (self.g * factor).clamp(0.0, 1.0),
            b: (self.b * factor).clamp(0.0, 1.0),
        }
    }

    fn to_gray(self) -> Self {
        let l = (0.299 * self.r + 0.587 * self.g + 0.114 * self.b).clamp(0.0, 1.0);
        Self::new(l, l, l)
    }

    fn for_mode(self, colored: bool) -> Self {
        if colored { self } else { self.to_gray() }
    }
}

/// Exports a printable A4 PDF assembly guide directly to disk.
pub fn write_guide_pdf_file(
    path: &Path,
    mesh: &Mesh,
    pattern: &UnfoldedPattern,
    config: &UnfoldConfig,
    title: &str,
    options: &GuidePdfOptions,
) -> Result<GuidePdfSummary, IoError> {
    let (bytes, summary) = export_guide_pdf_bytes(mesh, pattern, config, title, options);
    fs::write(path, &bytes)?;
    Ok(summary)
}

/// Generates a complete printable A4 PDF assembly guide in memory.
#[allow(clippy::too_many_lines)]
#[must_use]
pub fn export_guide_pdf_bytes(
    mesh: &Mesh,
    pattern: &UnfoldedPattern,
    config: &UnfoldConfig,
    title: &str,
    options: &GuidePdfOptions,
) -> (Vec<u8>, GuidePdfSummary) {
    let plan = build_assembly_plan(mesh, pattern, config);
    let steps_per_page = options.steps_per_page.clamp(1, 8);
    let (cols, rows) = grid_for_steps_per_page(steps_per_page);
    let capacity = cols * rows;

    let pw = A4_W_MM * PT_PER_MM;
    let ph = A4_H_MM * PT_PER_MM;
    let m = MARGIN_MM * PT_PER_MM;

    let mat_colors = compute_material_colors(mesh);
    let (baked_images, island_tex_map) = if options.show_textures && mesh.has_textures() {
        bake_subtle_island_textures(pattern, mesh, options.colored)
    } else {
        (Vec::new(), HashMap::new())
    };
    let mut page_streams: Vec<String> = Vec::new();

    // 1. Cover / overview page
    page_streams.push(render_cover_page(
        mesh,
        pattern,
        config,
        &plan,
        &mat_colors,
        title,
        options.colored,
        pw,
        ph,
        m,
    ));

    // 2. Optional parts index page(s)
    if options.include_parts_index && !plan.steps.is_empty() {
        let index_pages = render_parts_index_pages(
            pattern,
            &plan,
            title,
            options.colored,
            options.show_component_names,
            &baked_images,
            &island_tex_map,
            pw,
            ph,
            m,
        );
        page_streams.extend(index_pages);
    }

    // 3. Step-by-step grid pages
    let total_step_pages = plan.steps.len().div_ceil(capacity).max(1);
    for (p_idx, chunk) in plan.steps.chunks(capacity).enumerate() {
        let mut s = String::with_capacity(8192);
        let page_num = page_streams.len() + 1;
        draw_page_header(
            &mut s,
            title,
            &format!(
                "Schritt {}–{} von {}",
                chunk.first().map_or(1, |st| st.step_number),
                chunk.last().map_or(1, |st| st.step_number),
                plan.steps.len()
            ),
            options.colored,
            pw,
            ph,
            m,
        );

        let header_h = 26.0;
        let footer_h = 18.0;
        let gap = 10.0;
        let area_x = m;
        let area_y = m + footer_h;
        let area_w = pw - 2.0 * m;
        let area_h = ph - 2.0 * m - header_h - footer_h;
        let cell_w = (area_w - gap * ((cols - 1) as f64)) / (cols as f64);
        let cell_h = (area_h - gap * ((rows - 1) as f64)) / (rows as f64);

        for (slot, step) in chunk.iter().enumerate() {
            let col = slot % cols;
            let row = slot / cols;
            let rect = RectPt {
                x: area_x + (col as f64) * (cell_w + gap),
                y: area_y + area_h - ((row + 1) as f64) * cell_h - (row as f64) * gap,
                w: cell_w,
                h: cell_h,
            };
            draw_step_card(
                &mut s,
                mesh,
                pattern,
                config,
                &plan,
                step,
                &mat_colors,
                options.colored,
                options.show_component_names,
                &baked_images,
                &island_tex_map,
                rect,
            );
        }

        // Fill one trailing empty slot with a concise crafting tip box.
        if p_idx + 1 == total_step_pages && chunk.len() < capacity {
            let slot = chunk.len();
            let col = slot % cols;
            let row = slot / cols;
            let tip_rect = RectPt {
                x: area_x + (col as f64) * (cell_w + gap),
                y: area_y + area_h - ((row + 1) as f64) * cell_h - (row as f64) * gap,
                w: cell_w,
                h: cell_h,
            };
            draw_tips_card(&mut s, &plan, options.colored, tip_rect);
        }

        draw_page_footer(&mut s, page_num, title, pw, m);
        page_streams.push(s);
    }

    // Back-patch total page count in footers cleanly if desired (simple page number already shown).
    let guide_title = format!("{title} - Bauanleitung");
    let bytes = assemble_pdf_document(&page_streams, &baked_images, &guide_title, pw, ph);
    let summary = GuidePdfSummary {
        page_count: page_streams.len(),
        step_count: plan.steps.len(),
        steps_per_page: capacity,
        byte_len: bytes.len(),
    };
    (bytes, summary)
}

/// Bakes each textured island in its unrotated local frame and softens RGB toward white
/// so fold lines and active seam highlights stay easy to read.
fn bake_subtle_island_textures(
    pattern: &UnfoldedPattern,
    mesh: &Mesh,
    colored: bool,
) -> (Vec<(usize, BakedIslandImage)>, HashMap<usize, usize>) {
    let materials = mesh.materials();
    let mut baked_list: Vec<(usize, BakedIslandImage)> = Vec::new();
    let mut map: HashMap<usize, usize> = HashMap::new();

    for (idx, island) in pattern.islands.iter().enumerate() {
        let mut local_island = island.clone();
        local_island.transform = Transform2D::IDENTITY;
        let Some(mut baked) = bake_island_texture(&local_island, materials, GUIDE_TEX_DPI, 0.0)
        else {
            continue;
        };
        let opacity = GUIDE_TEX_OPACITY;
        let white_mix = 1.0 - opacity;
        for px in baked.image.rgba.as_chunks_mut::<4>().0 {
            if px[3] == 0 {
                continue;
            }
            let (base_r, base_g, base_b) = if colored {
                (f64::from(px[0]), f64::from(px[1]), f64::from(px[2]))
            } else {
                let luma = 0.299 * f64::from(px[0])
                    + 0.587 * f64::from(px[1])
                    + 0.114 * f64::from(px[2]);
                (luma, luma, luma)
            };
            px[0] = (base_r * opacity + 255.0 * white_mix).round().clamp(0.0, 255.0) as u8;
            px[1] = (base_g * opacity + 255.0 * white_mix).round().clamp(0.0, 255.0) as u8;
            px[2] = (base_b * opacity + 255.0 * white_mix).round().clamp(0.0, 255.0) as u8;
        }
        let img_idx = baked_list.len();
        baked_list.push((island.id, baked));
        map.insert(idx, img_idx);
    }

    (baked_list, map)
}

fn grid_for_steps_per_page(requested: usize) -> (usize, usize) {
    match requested {
        1 => (1, 1),
        2 => (1, 2),
        3 | 4 => (2, 2),
        5 | 6 => (2, 3),
        _ => (2, 4),
    }
}

fn compute_material_colors(mesh: &Mesh) -> Vec<Rgb> {
    let default_col = Rgb::new(0.72, 0.80, 0.88);
    let mats = mesh.materials();
    if mats.is_empty() {
        return Vec::new();
    }
    mats.iter()
        .map(|mat| {
            if let Some(tex) = &mat.diffuse_texture {
                let mut sum_r = 0.0_f64;
                let mut sum_g = 0.0_f64;
                let mut sum_b = 0.0_f64;
                let mut count = 0usize;
                let step = (tex.rgba.len() / 4 / 256).max(1) * 4;
                let mut idx = 0usize;
                while idx + 3 < tex.rgba.len() {
                    if tex.rgba[idx + 3] > 20 {
                        sum_r += f64::from(tex.rgba[idx]) / 255.0;
                        sum_g += f64::from(tex.rgba[idx + 1]) / 255.0;
                        sum_b += f64::from(tex.rgba[idx + 2]) / 255.0;
                        count += 1;
                    }
                    idx += step;
                }
                if count > 0 {
                    let inv = 1.0 / (count as f64);
                    return Rgb::new(sum_r * inv, sum_g * inv, sum_b * inv);
                }
            }
            let c = mat.diffuse_color;
            let lum = u16::from(c[0]) + u16::from(c[1]) + u16::from(c[2]);
            if lum > 15 {
                Rgb::new(
                    f64::from(c[0]) / 255.0,
                    f64::from(c[1]) / 255.0,
                    f64::from(c[2]) / 255.0,
                )
            } else {
                default_col
            }
        })
        .collect()
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn render_cover_page(
    mesh: &Mesh,
    pattern: &UnfoldedPattern,
    config: &UnfoldConfig,
    plan: &AssemblyPlan,
    mat_colors: &[Rgb],
    title: &str,
    colored: bool,
    pw: f64,
    ph: f64,
    m: f64,
) -> String {
    let mut s = String::with_capacity(8192);
    let accent = Rgb::new(0.12, 0.36, 0.62).for_mode(colored);
    let banner_h = 68.0;
    let banner_y = ph - m - banner_h;
    fill_rect(&mut s, m, banner_y, pw - 2.0 * m, banner_h, accent);
    draw_text(&mut s, m + 18.0, banner_y + 38.0, 22.0, Rgb::new(1.0, 1.0, 1.0), title);
    draw_text(
        &mut s,
        m + 18.0,
        banner_y + 16.0,
        11.0,
        Rgb::new(0.84, 0.91, 0.98),
        "Bauanleitung  |  FoldCraft 1:1 Papiermodell",
    );

    // Dual 3D preview box (front + rear isometric).
    let hero_y = banner_y - 310.0;
    let hero_h = 292.0;
    let hero_w = pw - 2.0 * m;
    let main_w = hero_w * 0.63;
    let side_w = hero_w - main_w - 10.0;

    let front_rect = RectPt {
        x: m,
        y: hero_y,
        w: main_w,
        h: hero_h,
    };
    let back_rect = RectPt {
        x: m + main_w + 10.0,
        y: hero_y,
        w: side_w,
        h: hero_h,
    };
    draw_card_frame(&mut s, front_rect, Rgb::new(0.97, 0.98, 0.99));
    draw_text(
        &mut s,
        front_rect.x + 10.0,
        front_rect.y + front_rect.h - 18.0,
        9.0,
        Rgb::new(0.32, 0.38, 0.45),
        "Vorderansicht (3D)",
    );
    render_3d_preview(
        &mut s,
        mesh,
        pattern,
        config,
        None,
        &BTreeSet::new(),
        None,
        mat_colors,
        colored,
        0.55,
        0.42,
        RectPt {
            x: front_rect.x + 12.0,
            y: front_rect.y + 12.0,
            w: front_rect.w - 24.0,
            h: front_rect.h - 36.0,
        },
    );

    draw_card_frame(&mut s, back_rect, Rgb::new(0.97, 0.98, 0.99));
    draw_text(
        &mut s,
        back_rect.x + 10.0,
        back_rect.y + back_rect.h - 18.0,
        9.0,
        Rgb::new(0.32, 0.38, 0.45),
        "Rueckansicht (3D)",
    );
    render_3d_preview(
        &mut s,
        mesh,
        pattern,
        config,
        None,
        &BTreeSet::new(),
        None,
        mat_colors,
        colored,
        0.55 + std::f64::consts::PI,
        0.42,
        RectPt {
            x: back_rect.x + 10.0,
            y: back_rect.y + 10.0,
            w: back_rect.w - 20.0,
            h: back_rect.h - 34.0,
        },
    );

    // Stats grid
    let stats_y = hero_y - 102.0;
    let stats_h = 84.0;
    let stats = [
        ("Teile / Schritte", format!("{}", plan.steps.len())),
        ("Druckboegen", format!("{}", plan.total_pages)),
        (
            "Groesse (mm)",
            format!(
                "{:.0} x {:.0} x {:.0}",
                plan.model_size_mm.x, plan.model_size_mm.y, plan.model_size_mm.z
            ),
        ),
        ("Schwierigkeit", plan.difficulty_label.to_string()),
        ("Bauzeit", format!("ca. {} min", plan.estimated_minutes)),
    ];
    let sw = (hero_w - 8.0 * 4.0) / 5.0;
    for (i, (label, val)) in stats.iter().enumerate() {
        let r = RectPt {
            x: m + (i as f64) * (sw + 8.0),
            y: stats_y,
            w: sw,
            h: stats_h,
        };
        draw_card_frame(&mut s, r, Rgb::new(0.95, 0.97, 0.99));
        draw_text(
            &mut s,
            r.x + 8.0,
            r.y + r.h - 22.0,
            8.0,
            Rgb::new(0.36, 0.42, 0.48),
            label,
        );
        draw_text(
            &mut s,
            r.x + 8.0,
            r.y + 26.0,
            13.0,
            Rgb::new(0.10, 0.14, 0.20),
            val,
        );
    }

    // Visual legend card
    let leg_y = stats_y - 178.0;
    let leg_h = 160.0;
    let leg_rect = RectPt {
        x: m,
        y: leg_y,
        w: hero_w,
        h: leg_h,
    };
    draw_card_frame(&mut s, leg_rect, Rgb::new(1.0, 1.0, 1.0));
    draw_text(
        &mut s,
        leg_rect.x + 14.0,
        leg_rect.y + leg_rect.h - 24.0,
        11.0,
        accent,
        "Symbol-Legende",
    );

    let left_x = leg_rect.x + 18.0;
    let right_x = leg_rect.x + leg_rect.w * 0.52;
    let mut ly = leg_rect.y + leg_rect.h - 54.0;
    draw_legend_line(&mut s, left_x, ly, Rgb::new(0.15, 0.18, 0.22), 1.2, None, "Schnittkante (ausschneiden)");
    ly -= 28.0;
    draw_legend_line(
        &mut s,
        left_x,
        ly,
        Rgb::new(0.82, 0.28, 0.18).for_mode(colored),
        1.1,
        Some("[4 2] 0"),
        "Bergfalz (nach aussen falten)",
    );
    ly -= 28.0;
    draw_legend_line(
        &mut s,
        left_x,
        ly,
        Rgb::new(0.18, 0.42, 0.78).for_mode(colored),
        1.1,
        Some("[5 2 1 2] 0"),
        "Talfalz (nach innen falten)",
    );
    ly -= 28.0;
    draw_legend_line(
        &mut s,
        left_x,
        ly,
        Rgb::new(0.10, 0.62, 0.32).for_mode(colored),
        1.8,
        None,
        "Aktive Klebenaht im Schritt (#Nr)",
    );

    let mut ry = leg_rect.y + leg_rect.h - 54.0;
    fill_rect(&mut s, right_x, ry - 5.0, 26.0, 12.0, Rgb::new(0.86, 0.88, 0.91).for_mode(colored));
    draw_text(&mut s, right_x + 34.0, ry - 2.0, 9.5, Rgb::new(0.15, 0.18, 0.22), "Bereits geklebte Teile (Ghost)");
    ry -= 28.0;
    fill_rect(&mut s, right_x, ry - 5.0, 26.0, 12.0, Rgb::new(0.16, 0.62, 0.72).for_mode(colored));
    draw_text(&mut s, right_x + 34.0, ry - 2.0, 9.5, Rgb::new(0.15, 0.18, 0.22), "Neues Teil in diesem Schritt");
    ry -= 28.0;
    fill_rect(&mut s, right_x, ry - 5.0, 26.0, 12.0, Rgb::new(0.99, 0.94, 0.80).for_mode(colored));
    draw_text(&mut s, right_x + 34.0, ry - 2.0, 9.5, Rgb::new(0.15, 0.18, 0.22), "Klebelasche (Klebstoff auftragen)");
    ry -= 28.0;
    draw_legend_line(
        &mut s,
        right_x,
        ry,
        Rgb::new(0.10, 0.62, 0.32).for_mode(colored),
        1.4,
        Some("[3 2] 0"),
        "Ansetzrichtung (Pfeil)",
    );

    // Quick build advice strip
    let tip_y = m + 36.0;
    draw_card_frame(
        &mut s,
        RectPt {
            x: m,
            y: tip_y,
            w: hero_w,
            h: 58.0,
        },
        Rgb::new(0.99, 0.97, 0.91).for_mode(colored),
    );
    draw_text(
        &mut s,
        m + 14.0,
        tip_y + 36.0,
        9.5,
        Rgb::new(0.55, 0.36, 0.08).for_mode(colored),
        "Kurztipp fuer ein sauberes Ergebnis:",
    );
    draw_text(
        &mut s,
        m + 14.0,
        tip_y + 16.0,
        8.5,
        Rgb::new(0.24, 0.26, 0.28),
        "Faltlinien vor dem Ausschneiden leicht anritzen. Teile erst sortieren (T1..TN), Laschen duenn bestreichen.",
    );

    draw_page_footer(&mut s, 1, title, pw, m);
    s
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn render_parts_index_pages(
    pattern: &UnfoldedPattern,
    plan: &AssemblyPlan,
    title: &str,
    colored: bool,
    show_component_names: bool,
    baked_images: &[(usize, BakedIslandImage)],
    island_tex_map: &HashMap<usize, usize>,
    pw: f64,
    ph: f64,
    m: f64,
) -> Vec<String> {
    let cols = 4usize;
    let rows = 5usize;
    let cap = cols * rows;
    let mut pages = Vec::new();

    for (chunk_idx, chunk) in plan.steps.chunks(cap).enumerate() {
        let mut s = String::with_capacity(6144);
        draw_page_header(
            &mut s,
            title,
            &format!("Teile-Uebersicht ({} Teile)", plan.steps.len()),
            colored,
            pw,
            ph,
            m,
        );
        let header_h = 26.0;
        let footer_h = 18.0;
        let gap = 8.0;
        let area_w = pw - 2.0 * m;
        let area_h = ph - 2.0 * m - header_h - footer_h;
        let cell_w = (area_w - gap * ((cols - 1) as f64)) / (cols as f64);
        let cell_h = (area_h - gap * ((rows - 1) as f64)) / (rows as f64);

        for (slot, step) in chunk.iter().enumerate() {
            let col = slot % cols;
            let row = slot / cols;
            let rect = RectPt {
                x: m + (col as f64) * (cell_w + gap),
                y: m + footer_h + area_h - ((row + 1) as f64) * cell_h - (row as f64) * gap,
                w: cell_w,
                h: cell_h,
            };
            draw_card_frame(&mut s, rect, Rgb::new(0.99, 0.99, 1.0));
            let badge_col = Rgb::new(0.12, 0.36, 0.62).for_mode(colored);
            fill_rect(&mut s, rect.x + 6.0, rect.y + rect.h - 20.0, 28.0, 14.0, badge_col);
            draw_text(
                &mut s,
                rect.x + 11.0,
                rect.y + rect.h - 16.0,
                8.5,
                Rgb::new(1.0, 1.0, 1.0),
                &step.part_label,
            );
            draw_text(
                &mut s,
                rect.x + rect.w - 42.0,
                rect.y + rect.h - 16.0,
                7.8,
                Rgb::new(0.32, 0.38, 0.45),
                &format!("Bogen {}", step.sheet_page),
            );
            let island = &pattern.islands[step.island_idx];
            let tex_ref = island_tex_map
                .get(&step.island_idx)
                .map(|&k| (k, &baked_images[k].1));
            let comp_name = show_component_names
                .then_some(island.component_name.as_deref())
                .flatten()
                .map(str::trim)
                .filter(|name| !name.is_empty());
            let mini_bottom = if comp_name.is_some() { 26.0 } else { 18.0 };
            draw_2d_island_mini(
                &mut s,
                island,
                &BTreeSet::new(),
                tex_ref,
                colored,
                RectPt {
                    x: rect.x + 8.0,
                    y: rect.y + mini_bottom,
                    w: rect.w - 16.0,
                    h: (rect.h - 24.0 - mini_bottom).max(16.0),
                },
            );
            if let Some(cname) = comp_name {
                let clipped = clip_ascii_label(cname, 22);
                draw_text(
                    &mut s,
                    rect.x + 8.0,
                    rect.y + 15.0,
                    6.8,
                    Rgb::new(0.16, 0.24, 0.34),
                    &clipped,
                );
            }
            let footer_line = if let Some(badge) = island.backing.guide_badge() {
                format!("S.{} | {badge}", step.step_number)
            } else {
                format!("Schritt {}  |  {} Laschen", step.step_number, step.flap_count)
            };
            draw_text(
                &mut s,
                rect.x + 8.0,
                rect.y + 6.0,
                7.0,
                if island.backing.is_cardboard() {
                    Rgb::new(0.62, 0.36, 0.06).for_mode(colored)
                } else {
                    Rgb::new(0.40, 0.45, 0.50)
                },
                &footer_line,
            );
        }

        draw_page_footer(&mut s, 2 + chunk_idx, title, pw, m);
        pages.push(s);
    }
    pages
}

fn clip_ascii_label(input: &str, max_chars: usize) -> String {
    if input.chars().count() <= max_chars {
        input.to_string()
    } else {
        let keep = max_chars.saturating_sub(2);
        format!("{}..", input.chars().take(keep).collect::<String>())
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn draw_step_card(
    s: &mut String,
    mesh: &Mesh,
    pattern: &UnfoldedPattern,
    config: &UnfoldConfig,
    plan: &AssemblyPlan,
    step: &AssemblyStep,
    mat_colors: &[Rgb],
    colored: bool,
    show_component_names: bool,
    baked_images: &[(usize, BakedIslandImage)],
    island_tex_map: &HashMap<usize, usize>,
    rect: RectPt,
) {
    draw_card_frame(s, rect, Rgb::new(1.0, 1.0, 1.0));
    let accent = Rgb::new(0.12, 0.36, 0.62).for_mode(colored);
    let hdr_h = 22.0;
    fill_rect(s, rect.x, rect.y + rect.h - hdr_h, rect.w, hdr_h, Rgb::new(0.93, 0.96, 0.99).for_mode(colored));
    // Step number badge
    fill_rect(s, rect.x + 6.0, rect.y + rect.h - hdr_h + 3.0, 22.0, 16.0, accent);
    let num_str = step.step_number.to_string();
    let num_dx = if num_str.len() == 1 { 14.0 } else { 11.0 };
    draw_text(
        s,
        rect.x + num_dx,
        rect.y + rect.h - hdr_h + 7.5,
        9.5,
        Rgb::new(1.0, 1.0, 1.0),
        &num_str,
    );
    let backing_badge = pattern
        .islands
        .get(step.island_idx)
        .and_then(|isl| isl.backing.guide_badge());
    let header_title = if show_component_names
        && let Some(cname) = pattern
            .islands
            .get(step.island_idx)
            .and_then(|isl| isl.component_name.as_deref())
            .map(str::trim)
            .filter(|name| !name.is_empty())
    {
        let reserve = if backing_badge.is_some() { 165.0 } else { 110.0 };
        let max_chars = ((rect.w - reserve) / 5.0).clamp(8.0, 30.0) as usize;
        if let Some(badge) = backing_badge {
            format!("{} - {} {badge}", step.part_label, clip_ascii_label(cname, max_chars))
        } else {
            format!("{} - {}", step.part_label, clip_ascii_label(cname, max_chars))
        }
    } else if let Some(badge) = backing_badge {
        format!("Teil {} {badge}", step.part_label)
    } else {
        format!("Teil {}", step.part_label)
    };
    draw_text(
        s,
        rect.x + 34.0,
        rect.y + rect.h - hdr_h + 7.5,
        9.0,
        Rgb::new(0.10, 0.14, 0.20),
        &header_title,
    );
    let page_lbl = format!("Bogen S. {}", step.sheet_page);
    let est_w = (page_lbl.len() as f64) * 4.4;
    draw_text(
        s,
        rect.x + rect.w - est_w - 8.0,
        rect.y + rect.h - hdr_h + 7.5,
        8.2,
        Rgb::new(0.32, 0.38, 0.45),
        &page_lbl,
    );

    let footer_h = 22.0;
    let body_y = rect.y + footer_h;
    let body_h = (rect.h - hdr_h - footer_h).max(24.0);
    let landscape_card = rect.w >= body_h * 1.15;

    let (view3d_rect, mini2d_rect) = if landscape_card {
        let w3 = (rect.w - 18.0) * 0.62;
        (
            RectPt {
                x: rect.x + 6.0,
                y: body_y + 4.0,
                w: w3,
                h: body_h - 8.0,
            },
            RectPt {
                x: rect.x + 12.0 + w3,
                y: body_y + 4.0,
                w: rect.w - 18.0 - w3,
                h: body_h - 8.0,
            },
        )
    } else {
        let h3 = (body_h - 12.0) * 0.62;
        (
            RectPt {
                x: rect.x + 6.0,
                y: body_y + body_h - h3 - 4.0,
                w: rect.w - 12.0,
                h: h3,
            },
            RectPt {
                x: rect.x + 6.0,
                y: body_y + 4.0,
                w: rect.w - 12.0,
                h: body_h - h3 - 10.0,
            },
        )
    };

    // Soft divider box for the 2D part mini-preview
    draw_card_frame(s, mini2d_rect, Rgb::new(0.97, 0.98, 0.99));

    let prev_islands: BTreeSet<usize> = plan
        .steps
        .iter()
        .take(step.step_number.saturating_sub(1))
        .map(|st| st.island_idx)
        .collect();

    // Pick a viewing yaw that turns toward the new part's attach direction.
    let dir = step.attach_direction_3d;
    let yaw = if dir.x.abs() + dir.z.abs() > 1e-3 {
        dir.x.atan2(dir.z) + 0.45
    } else {
        0.55
    };
    let pitch = 0.38;

    let arrow = if prev_islands.is_empty() {
        None
    } else {
        Some((step.centroid_3d, dir))
    };

    render_3d_preview(
        s,
        mesh,
        pattern,
        config,
        Some(step.island_idx),
        &prev_islands,
        arrow,
        mat_colors,
        colored,
        yaw,
        pitch,
        view3d_rect,
    );

    let active_pids: BTreeSet<usize> = step.active_pair_ids.iter().copied().collect();
    let tex_ref = island_tex_map
        .get(&step.island_idx)
        .map(|&k| (k, &baked_images[k].1));
    draw_2d_island_mini(
        s,
        &pattern.islands[step.island_idx],
        &active_pids,
        tex_ref,
        colored,
        RectPt {
            x: mini2d_rect.x + 6.0,
            y: mini2d_rect.y + 6.0,
            w: (mini2d_rect.w - 12.0).max(8.0),
            h: (mini2d_rect.h - 12.0).max(8.0),
        },
    );

    // Footer metadata line (seam pair IDs + fold summary / closing tip)
    let _ = writeln!(s, "q 0.84 0.88 0.92 RG 0.4 w {:.2} {:.2} m {:.2} {:.2} l S Q", rect.x, rect.y + footer_h, rect.x + rect.w, rect.y + footer_h);
    let info = if step.active_pair_ids.is_empty() {
        format!(
            "Startteil  |  B:{}  T:{}  Laschen:{}",
            step.mountain_fold_count, step.valley_fold_count, step.flap_count
        )
    } else {
        let mut shown: Vec<String> = step
            .active_pair_ids
            .iter()
            .take(6)
            .map(|id| format!("#{id}"))
            .collect();
        if step.active_pair_ids.len() > 6 {
            shown.push(format!("+{}", step.active_pair_ids.len() - 6));
        }
        let suffix = if step.is_closing_part {
            "  [Letztes Teil: von innen andruecken]"
        } else {
            ""
        };
        format!("Kleben: {}{}", shown.join(" "), suffix)
    };
    let info_col = if step.is_closing_part {
        Rgb::new(0.76, 0.34, 0.08).for_mode(colored)
    } else {
        Rgb::new(0.22, 0.28, 0.34)
    };
    draw_text(s, rect.x + 8.0, rect.y + 7.5, 7.6, info_col, &info);
}

fn draw_tips_card(s: &mut String, plan: &AssemblyPlan, colored: bool, rect: RectPt) {
    draw_card_frame(s, rect, Rgb::new(0.99, 0.97, 0.91).for_mode(colored));
    let head_col = Rgb::new(0.55, 0.36, 0.08).for_mode(colored);
    draw_text(s, rect.x + 12.0, rect.y + rect.h - 26.0, 11.0, head_col, "Fertigstellung & Tipps");
    let lines = [
        format!("Insgesamt {} Teile, {} Laschen", plan.steps.len(), plan.total_flaps),
        "1. Alle Faltlinien vorab sanft vorfalten.".to_string(),
        "2. Kleber duenn auftragen, kurz anziehen lassen.".to_string(),
        "3. Bei letzten Laschen Pinzette oder Holzstab nutzen.".to_string(),
        "4. Modell auf ebener Flaeche trocknen lassen.".to_string(),
    ];
    let mut y = rect.y + rect.h - 52.0;
    for line in &lines {
        draw_text(s, rect.x + 12.0, y, 8.5, Rgb::new(0.24, 0.26, 0.28), line);
        y -= 18.0;
    }
}

struct TriDraw {
    pts: [(f64, f64); 3],
    depth: f64,
    fill: Rgb,
    stroke: Rgb,
    stroke_w: f64,
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn render_3d_preview(
    s: &mut String,
    mesh: &Mesh,
    pattern: &UnfoldedPattern,
    config: &UnfoldConfig,
    active_island: Option<usize>,
    ghost_islands: &BTreeSet<usize>,
    glue_arrow: Option<(Vec3, Vec3)>,
    mat_colors: &[Rgb],
    colored: bool,
    yaw: f64,
    pitch: f64,
    rect: RectPt,
) {
    let scale = config.scale.max(1e-6);
    let verts = mesh.vertices();
    let faces = mesh.faces();
    if verts.is_empty() || faces.is_empty() {
        return;
    }

    // Center across the full mesh so camera scale stays steady across steps.
    let mut bb_min = Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
    let mut bb_max = Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    for &v in verts {
        let sv = v * scale;
        bb_min = bb_min.min(sv);
        bb_max = bb_max.max(sv);
    }
    let center = (bb_min + bb_max) * 0.5;
    let cy = yaw.cos();
    let sy = yaw.sin();
    let cp = pitch.cos();
    let sp = pitch.sin();

    let project_raw = |p: Vec3| -> (f64, f64, f64) {
        let d = p - center;
        let x1 = d.x * cy - d.z * sy;
        let z1 = d.x * sy + d.z * cy;
        let y2 = d.y * cp - z1 * sp;
        let z2 = d.y * sp + z1 * cp;
        (x1, y2, z2)
    };

    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for &v in verts {
        let (px, py, _) = project_raw(v * scale);
        min_x = min_x.min(px);
        max_x = max_x.max(px);
        min_y = min_y.min(py);
        max_y = max_y.max(py);
    }
    let span_x = (max_x - min_x).max(1.0);
    let span_y = (max_y - min_y).max(1.0);
    let fit = (rect.w * 0.88 / span_x).min(rect.h * 0.88 / span_y);
    let center_proj_x = f64::midpoint(min_x, max_x);
    let center_proj_y = f64::midpoint(min_y, max_y);
    let cx = rect.x + rect.w * 0.5;
    let cy_pt = rect.y + rect.h * 0.5;

    let to_pt = |p: Vec3| -> (f64, f64, f64) {
        let (px, py, pz) = project_raw(p);
        (cx + (px - center_proj_x) * fit, cy_pt + (py - center_proj_y) * fit, pz)
    };

    let light_dir = Vec3::new(0.45, 0.72, 0.53)
        .normalized()
        .unwrap_or(Vec3::new(0.0, 1.0, 0.0));

    // Collect drawable triangles with depth sorting (back-to-front painter's algorithm).
    let mut tris: Vec<TriDraw> = Vec::new();
    let show_all = active_island.is_none();

    for (isl_idx, island) in pattern.islands.iter().enumerate() {
        let is_active = active_island == Some(isl_idx);
        let is_ghost = ghost_islands.contains(&isl_idx);
        if !show_all && !is_active && !is_ghost {
            continue;
        }
        for f in &island.faces {
            let Some(&[i0, i1, i2]) = faces.get(f.face_id) else {
                continue;
            };
            let p0 = verts[i0] * scale;
            let p1 = verts[i1] * scale;
            let p2 = verts[i2] * scale;
            let n = (p1 - p0)
                .cross(p2 - p0)
                .normalized()
                .unwrap_or(Vec3::new(0.0, 1.0, 0.0));
            // Two-sided Lambert shading so interior faces of open shells read nicely too.
            let lambert = n.dot(light_dir).abs();
            let shade = 0.62 + 0.38 * lambert;

            let (fill, stroke, stroke_w) = if is_active {
                (
                    Rgb::new(0.16, 0.62, 0.72).for_mode(colored).shade(shade),
                    Rgb::new(0.86, 0.34, 0.06).for_mode(colored),
                    0.55,
                )
            } else if show_all {
                let base = f
                    .material_id
                    .and_then(|mid| mat_colors.get(mid).copied())
                    .unwrap_or_else(|| Rgb::new(0.72, 0.80, 0.88));
                (
                    base.for_mode(colored).shade(shade),
                    Rgb::new(0.28, 0.33, 0.40),
                    0.32,
                )
            } else {
                (
                    Rgb::new(0.86, 0.88, 0.91).shade(0.78 + 0.22 * lambert),
                    Rgb::new(0.58, 0.62, 0.68),
                    0.22,
                )
            };

            let q0 = to_pt(p0);
            let q1 = to_pt(p1);
            let q2 = to_pt(p2);
            tris.push(TriDraw {
                pts: [(q0.0, q0.1), (q1.0, q1.1), (q2.0, q2.1)],
                depth: (q0.2 + q1.2 + q2.2) / 3.0,
                fill,
                stroke,
                stroke_w,
            });
        }
    }

    tris.sort_by(|a, b| a.depth.total_cmp(&b.depth));

    let _ = writeln!(s, "q {:.2} {:.2} {:.2} {:.2} re W n", rect.x, rect.y, rect.w, rect.h);
    let _ = writeln!(s, "1 j 1 J");
    for t in &tris {
        let _ = writeln!(
            s,
            "{:.3} {:.3} {:.3} rg {:.3} {:.3} {:.3} RG {:.2} w {:.2} {:.2} m {:.2} {:.2} l {:.2} {:.2} l h B",
            t.fill.r,
            t.fill.g,
            t.fill.b,
            t.stroke.r,
            t.stroke.g,
            t.stroke.b,
            t.stroke_w,
            t.pts[0].0,
            t.pts[0].1,
            t.pts[1].0,
            t.pts[1].1,
            t.pts[2].0,
            t.pts[2].1,
        );
    }

    // Dashed green assembly arrow showing where the new part slides onto the model.
    if let Some((centroid, dir)) = glue_arrow {
        let model_diag = (bb_max - bb_min).length().max(1.0);
        let tip_3d = centroid + dir * (model_diag * 0.04);
        let tail_3d = centroid + dir * (model_diag * 0.28);
        let (tx, ty, _) = to_pt(tail_3d);
        let (hx, hy, _) = to_pt(tip_3d);
        let vx = hx - tx;
        let vy = hy - ty;
        let len = (vx * vx + vy * vy).sqrt();
        if len > 6.0 {
            let ac = Rgb::new(0.10, 0.62, 0.32).for_mode(colored);
            let _ = writeln!(
                s,
                "{:.3} {:.3} {:.3} RG {:.3} {:.3} {:.3} rg 1.4 w [3 2] 0 d {:.2} {:.2} m {:.2} {:.2} l S [] 0 d",
                ac.r, ac.g, ac.b, ac.r, ac.g, ac.b, tx, ty, hx, hy
            );
            let ux = vx / len;
            let uy = vy / len;
            let px = -uy;
            let py = ux;
            let al = 5.5_f64.min(len * 0.45);
            let aw = al * 0.48;
            let _ = writeln!(
                s,
                "{:.2} {:.2} m {:.2} {:.2} l {:.2} {:.2} l h f",
                hx,
                hy,
                hx - ux * al + px * aw,
                hy - uy * al + py * aw,
                hx - ux * al - px * aw,
                hy - uy * al - py * aw
            );
        }
    }
    let _ = writeln!(s, "Q");
}

#[allow(clippy::too_many_lines)]
fn draw_2d_island_mini(
    s: &mut String,
    island: &UnfoldedIsland,
    active_pair_ids: &BTreeSet<usize>,
    tex_ref: Option<(usize, &BakedIslandImage)>,
    colored: bool,
    rect: RectPt,
) {
    let bb = island.local_bbox;
    if !bb.is_valid() {
        return;
    }
    let width = bb.width().max(1e-3);
    let height = bb.height().max(1e-3);
    let scale = (rect.w * 0.90 / width).min(rect.h * 0.90 / height);
    let ox = rect.x + (rect.w - width * scale) * 0.5;
    let oy = rect.y + (rect.h - height * scale) * 0.5;
    let map = |pt: Vec2| -> (f64, f64) {
        let rx = pt.x - bb.min.x;
        let ry = pt.y - bb.min.y;
        (ox + rx * scale, oy + ry * scale)
    };

    let _ = writeln!(s, "q 1 j 1 J");
    // 1. Glue flaps (cream)
    let flap_fill = Rgb::new(0.99, 0.94, 0.80).for_mode(colored);
    let flap_stroke = Rgb::new(0.55, 0.48, 0.36).for_mode(colored);
    for flap in &island.flaps {
        if flap.polygon.len() < 3 {
            continue;
        }
        let p0 = map(flap.polygon[0]);
        let _ = write!(
            s,
            "{:.3} {:.3} {:.3} rg {:.3} {:.3} {:.3} RG 0.3 w {:.2} {:.2} m ",
            flap_fill.r, flap_fill.g, flap_fill.b, flap_stroke.r, flap_stroke.g, flap_stroke.b, p0.0, p0.1
        );
        for &pv in &flap.polygon[1..] {
            let p = map(pv);
            let _ = write!(s, "{:.2} {:.2} l ", p.0, p.1);
        }
        let _ = writeln!(s, "h B");
    }

    // 2. Island faces (white paper base when textured, light teal otherwise)
    let face_fill = if tex_ref.is_some() {
        Rgb::new(1.0, 1.0, 1.0)
    } else {
        Rgb::new(0.84, 0.94, 0.96).for_mode(colored)
    };
    let _ = writeln!(s, "{:.3} {:.3} {:.3} rg", face_fill.r, face_fill.g, face_fill.b);
    for f in &island.faces {
        let p0 = map(f.vertices_2d[0]);
        let p1 = map(f.vertices_2d[1]);
        let p2 = map(f.vertices_2d[2]);
        let _ = writeln!(
            s,
            "{:.2} {:.2} m {:.2} {:.2} l {:.2} {:.2} l h f",
            p0.0, p0.1, p1.0, p1.1, p2.0, p2.1
        );
    }

    // 2b. Optional subtle 2D texture (baked in unrotated local Y-up coordinates)
    if let Some((img_idx, baked)) = tex_ref {
        let bl = map(baked.origin_mm);
        let img_width_pt = baked.width_mm * scale;
        let img_height_pt = baked.height_mm * scale;
        let _ = writeln!(
            s,
            "q {img_width_pt:.3} 0 0 {img_height_pt:.3} {:.3} {:.3} cm /Im{img_idx} Do Q",
            bl.0, bl.1
        );
    }

    // 3. Edges (cut, mountain/valley fold, active glue seams)
    for edge in &island.edges {
        let p_start = map(edge.p0);
        let p_end = map(edge.p1);
        let is_active_seam = edge
            .pair_id
            .is_some_and(|pid| active_pair_ids.contains(&pid));
        match edge.kind {
            PatternEdgeKind::Valley => {
                let col = Rgb::new(0.18, 0.42, 0.78).for_mode(colored);
                let _ = writeln!(
                    s,
                    "{:.3} {:.3} {:.3} RG 0.45 w [3 1.5 0.8 1.5] 0 d {:.2} {:.2} m {:.2} {:.2} l S",
                    col.r, col.g, col.b, p_start.0, p_start.1, p_end.0, p_end.1
                );
            }
            PatternEdgeKind::Mountain => {
                let col = Rgb::new(0.82, 0.28, 0.18).for_mode(colored);
                let _ = writeln!(
                    s,
                    "{:.3} {:.3} {:.3} RG 0.45 w [2.5 1.5] 0 d {:.2} {:.2} m {:.2} {:.2} l S",
                    col.r, col.g, col.b, p_start.0, p_start.1, p_end.0, p_end.1
                );
            }
            PatternEdgeKind::Cut => {
                if is_active_seam {
                    let col = Rgb::new(0.10, 0.62, 0.32).for_mode(colored);
                    let _ = writeln!(
                        s,
                        "{:.3} {:.3} {:.3} RG 1.15 w [] 0 d {:.2} {:.2} m {:.2} {:.2} l S",
                        col.r, col.g, col.b, p_start.0, p_start.1, p_end.0, p_end.1
                    );
                } else {
                    let _ = writeln!(
                        s,
                        "0.16 0.19 0.23 RG 0.55 w [] 0 d {:.2} {:.2} m {:.2} {:.2} l S",
                        p_start.0, p_start.1, p_end.0, p_end.1
                    );
                }
            }
            PatternEdgeKind::Flat => {}
        }
    }
    let _ = writeln!(s, "Q");
}

fn draw_page_header(
    s: &mut String,
    title: &str,
    subtitle: &str,
    colored: bool,
    pw: f64,
    ph: f64,
    m: f64,
) {
    let accent = Rgb::new(0.12, 0.36, 0.62).for_mode(colored);
    let y = ph - m - 16.0;
    draw_text(s, m, y + 4.0, 11.0, accent, title);
    let sw = (subtitle.len() as f64) * 4.7;
    draw_text(s, pw - m - sw, y + 4.0, 9.0, Rgb::new(0.32, 0.38, 0.45), subtitle);
    let _ = writeln!(
        s,
        "q {:.3} {:.3} {:.3} RG 0.8 w {:.2} {:.2} m {:.2} {:.2} l S Q",
        accent.r, accent.g, accent.b, m, y - 2.0, pw - m, y - 2.0
    );
}

fn draw_page_footer(s: &mut String, page_num: usize, title: &str, pw: f64, m: f64) {
    let _ = writeln!(
        s,
        "q 0.82 0.85 0.89 RG 0.4 w {:.2} {:.2} m {:.2} {:.2} l S Q",
        m,
        m + 12.0,
        pw - m,
        m + 12.0
    );
    draw_text(
        s,
        m,
        m + 2.0,
        7.5,
        Rgb::new(0.45, 0.49, 0.54),
        &format!("FoldCraft Bauanleitung  |  {title}"),
    );
    draw_text(
        s,
        pw - m - 34.0,
        m + 2.0,
        7.5,
        Rgb::new(0.45, 0.49, 0.54),
        &format!("Seite {page_num}"),
    );
}

fn draw_card_frame(s: &mut String, rect: RectPt, fill: Rgb) {
    let _ = writeln!(
        s,
        "q {:.3} {:.3} {:.3} rg 0.80 0.84 0.88 RG 0.6 w {:.2} {:.2} {:.2} {:.2} re B Q",
        fill.r, fill.g, fill.b, rect.x, rect.y, rect.w, rect.h
    );
}

fn fill_rect(s: &mut String, left: f64, bottom: f64, width: f64, height: f64, fill: Rgb) {
    let _ = writeln!(
        s,
        "q {:.3} {:.3} {:.3} rg {:.2} {:.2} {:.2} {:.2} re f Q",
        fill.r, fill.g, fill.b, left, bottom, width, height
    );
}

fn draw_legend_line(
    s: &mut String,
    x: f64,
    y: f64,
    color: Rgb,
    width: f64,
    dash: Option<&str>,
    label: &str,
) {
    let dash_cmd = dash.unwrap_or("[] 0");
    let _ = writeln!(
        s,
        "q {:.3} {:.3} {:.3} RG {:.2} w {dash_cmd} d {:.2} {:.2} m {:.2} {:.2} l S Q",
        color.r,
        color.g,
        color.b,
        width,
        x,
        y,
        x + 26.0,
        y
    );
    draw_text(s, x + 34.0, y - 3.0, 9.5, Rgb::new(0.15, 0.18, 0.22), label);
}

fn draw_text(s: &mut String, x: f64, y: f64, size: f64, color: Rgb, text: &str) {
    let _ = writeln!(
        s,
        "BT /F1 {size:.1} Tf {:.3} {:.3} {:.3} rg {x:.2} {y:.2} Td ({}) Tj ET",
        color.r,
        color.g,
        color.b,
        escape_pdf_string(text)
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use foldcraft_core::{Command, CommandEngine, UnfoldStrategy, primitives};

    #[test]
    fn generates_colored_guide_pdf_with_configurable_steps_per_page() {
        let mesh = primitives::icosahedron(30.0).expect("icosahedron");
        let mut engine = CommandEngine::default();
        engine
            .execute(Command::LoadMesh {
                name: "Ikosaeder".to_string(),
                mesh,
            })
            .expect("load");
        let mut cfg = engine.document().config;
        cfg.strategy = UnfoldStrategy::Strips;
        engine.execute(Command::UpdateConfig(cfg)).expect("unfold");

        let doc = engine.document();
        let mesh = doc.mesh.as_ref().expect("mesh");
        let pat = doc.pattern.as_ref().expect("pattern");
        let plan = build_assembly_plan(mesh, pat, &doc.config);
        assert_eq!(plan.steps.len(), pat.islands.len());
        assert_ne!(plan.steps.len(), 0);

        // Check default 4 steps per page + cover + parts index.
        let (bytes4, sum4) =
            export_guide_pdf_bytes(mesh, pat, &doc.config, &doc.name, &GuidePdfOptions::default());
        assert!(bytes4.starts_with(b"%PDF-1.4\n"));
        assert!(bytes4.ends_with(b"%%EOF\n"));
        assert_eq!(sum4.steps_per_page, 4);
        assert_eq!(sum4.step_count, plan.steps.len());
        let text = String::from_utf8_lossy(&bytes4);
        assert!(text.contains("Bauanleitung"));
        assert!(text.contains("Symbol-Legende"));
        assert!(text.contains("Teile-Uebersicht"));
        assert!(text.contains("xref"));

        // Verify 2 steps/page yields at least as many pages as 6 steps/page.
        let (_, sum2) = export_guide_pdf_bytes(
            mesh,
            pat,
            &doc.config,
            &doc.name,
            &GuidePdfOptions {
                steps_per_page: 2,
                include_parts_index: false,
                colored: true,
                show_textures: false,
                ..GuidePdfOptions::default()
            },
        );
        let (_, sum6) = export_guide_pdf_bytes(
            mesh,
            pat,
            &doc.config,
            &doc.name,
            &GuidePdfOptions {
                steps_per_page: 6,
                include_parts_index: false,
                colored: false,
                show_textures: false,
                ..GuidePdfOptions::default()
            },
        );
        assert_eq!(sum2.steps_per_page, 2);
        assert_eq!(sum6.steps_per_page, 6);
        assert_eq!(sum2.page_count, 1 + plan.steps.len().div_ceil(2));
        assert_eq!(sum6.page_count, 1 + plan.steps.len().div_ceil(6));
        assert!(sum2.page_count >= sum6.page_count);
    }

    #[test]
    fn subtle_textures_are_opt_in_and_embedded_when_enabled() {
        let cube = primitives::textured_cube(40.0).expect("textured cube");
        let mut engine = CommandEngine::default();
        engine
            .execute(Command::LoadMesh {
                name: "WuerfelTex".to_string(),
                mesh: cube,
            })
            .expect("load");
        engine.execute(Command::UnfoldAll).expect("unfold");

        let doc = engine.document();
        let mesh = doc.mesh.as_ref().expect("mesh");
        let pat = doc.pattern.as_ref().expect("pattern");

        let default_opts = GuidePdfOptions::default();
        assert!(!default_opts.show_textures);
        let (off_bytes, _) =
            export_guide_pdf_bytes(mesh, pat, &doc.config, &doc.name, &default_opts);
        let off_text = String::from_utf8_lossy(&off_bytes);
        assert!(!off_text.contains("/Subtype /Image"));

        let on_opts = GuidePdfOptions {
            show_textures: true,
            ..default_opts
        };
        let (on_bytes, _) = export_guide_pdf_bytes(mesh, pat, &doc.config, &doc.name, &on_opts);
        let on_text = String::from_utf8_lossy(&on_bytes);
        assert!(on_text.contains("/Subtype /Image"));
        assert!(on_text.contains("/Filter /FlateDecode"));
        assert!(on_text.contains("/Im0 Do"));
    }
}
