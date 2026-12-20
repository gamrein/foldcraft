//! Headless SVG snapshot renderer for the 3D + 2D Split-View workspace.
//!
//! Used for visual verification, regression testing, and headless documentation screenshots.

use std::fmt::Write as _;

use crate::{AppController, DrawLabel, DrawLine, DrawRect, DrawTriangle, LineStyle, Rect2, palette};

/// Renders the current Split-View (3D viewport left, 2D pattern sheet right) to an SVG image.
pub fn render_split_preview_svg(ctrl: &mut AppController, width: f64, height: f64) -> String {
    let header_h = 34.0;
    let divider_w = 2.0;
    let half_w = (width - divider_w) * 0.5;
    let vp_h = (height - header_h).max(100.0);

    let vp_3d = Rect2::new(0.0, header_h, half_w, vp_h);
    let vp_2d = Rect2::new(half_w + divider_w, header_h, half_w, vp_h);

    let (scene_3d, scene_2d) = ctrl.build_scenes(vp_3d, vp_2d);

    let mut out = String::with_capacity(16_384);
    let _ = writeln!(out, r#"<?xml version="1.0" encoding="UTF-8"?>"#);
    let _ = writeln!(
        out,
        r#"<svg xmlns="http://www.w3.org/2000/svg" width="{width:.0}" height="{height:.0}" viewBox="0 0 {width:.0} {height:.0}">"#
    );

    // Clip paths for left (3D) and right (2D) viewports
    let _ = writeln!(out, "  <defs>");
    let _ = writeln!(
        out,
        r#"    <clipPath id="clip3d"><rect x="{:.1}" y="{:.1}" width="{:.1}" height="{:.1}"/></clipPath>"#,
        vp_3d.x, vp_3d.y, vp_3d.width, vp_3d.height
    );
    let _ = writeln!(
        out,
        r#"    <clipPath id="clip2d"><rect x="{:.1}" y="{:.1}" width="{:.1}" height="{:.1}"/></clipPath>"#,
        vp_2d.x, vp_2d.y, vp_2d.width, vp_2d.height
    );
    let _ = writeln!(out, "  </defs>");

    // Top bar
    let _ = writeln!(
        out,
        r##"  <rect x="0" y="0" width="{width:.1}" height="{header_h:.1}" fill="#181b22"/>"##
    );
    let _ = writeln!(
        out,
        r##"  <text x="14" y="22" fill="#e2e8f0" font-family="sans-serif" font-size="13" font-weight="600">FoldCraft — {} | 3D-Ansicht (links) &amp; 2D-Schnittbogen (rechts)</text>"##,
        escape_xml(&ctrl.document().name)
    );

    // 3D viewport background & primitives
    let _ = writeln!(
        out,
        r#"  <rect x="{:.1}" y="{:.1}" width="{:.1}" height="{:.1}" fill="{}"/>"#,
        vp_3d.x,
        vp_3d.y,
        vp_3d.width,
        vp_3d.height,
        palette::VIEWPORT_3D_BG.to_hex()
    );
    let _ = writeln!(out, r#"  <g clip-path="url(#clip3d)">"#);
    for line in &scene_3d.grid_lines {
        write_line(&mut out, line);
    }
    for tri in &scene_3d.triangles {
        write_triangle(&mut out, tri);
    }
    for line in &scene_3d.edge_lines {
        write_line(&mut out, line);
    }
    for line in &scene_3d.highlight_lines {
        write_line(&mut out, line);
    }
    for line in &scene_3d.gizmo_lines {
        write_line(&mut out, line);
    }
    for label in &scene_3d.gizmo_labels {
        write_label(&mut out, label);
    }
    let _ = writeln!(out, "  </g>");

    // Split divider
    let _ = writeln!(
        out,
        r##"  <rect x="{half_w:.1}" y="{header_h:.1}" width="{divider_w:.1}" height="{vp_h:.1}" fill="#0f172a"/>"##
    );

    write_scene_2d_svg(&mut out, vp_2d, &scene_2d);
    let _ = writeln!(out, "</svg>");
    out
}

fn write_scene_2d_svg(out: &mut String, vp_2d: Rect2, scene_2d: &crate::Scene2D) {
    let _ = writeln!(
        out,
        r#"  <rect x="{:.1}" y="{:.1}" width="{:.1}" height="{:.1}" fill="{}"/>"#,
        vp_2d.x,
        vp_2d.y,
        vp_2d.width,
        vp_2d.height,
        palette::VIEWPORT_2D_BG.to_hex()
    );
    let _ = writeln!(out, r#"  <g clip-path="url(#clip2d)">"#);
    for rect in &scene_2d.page_rects {
        write_rect(out, rect);
    }
    for label in &scene_2d.page_labels {
        write_label(out, label);
    }
    for tri in &scene_2d.triangles {
        write_triangle(out, tri);
    }
    for line in &scene_2d.lines {
        write_line(out, line);
    }
    for rect in &scene_2d.overlay_rects {
        write_rect(out, rect);
    }
    for line in &scene_2d.highlight_lines {
        write_line(out, line);
    }
    for label in &scene_2d.island_labels {
        write_label(out, label);
    }
    let _ = writeln!(out, "  </g>");
}

fn write_triangle(out: &mut String, tri: &DrawTriangle) {
    let [p0, p1, p2] = tri.points;
    let _ = writeln!(
        out,
        r#"    <polygon points="{:.2},{:.2} {:.2},{:.2} {:.2},{:.2}" fill="{}" fill-opacity="{:.3}" stroke="none"/>"#,
        p0.x,
        p0.y,
        p1.x,
        p1.y,
        p2.x,
        p2.y,
        tri.fill.to_hex(),
        tri.fill.alpha_f64()
    );
}

fn write_line(out: &mut String, line: &DrawLine) {
    let dash = match line.style {
        LineStyle::Solid => "",
        LineStyle::Dashed => r#" stroke-dasharray="6,3""#,
        LineStyle::DashDot => r#" stroke-dasharray="6,2.5,1.5,2.5""#,
        LineStyle::Dotted => r#" stroke-dasharray="2,3""#,
    };
    let _ = writeln!(
        out,
        r#"    <line x1="{:.2}" y1="{:.2}" x2="{:.2}" y2="{:.2}" stroke="{}" stroke-opacity="{:.3}" stroke-width="{:.2}" stroke-linecap="round"{dash}/>"#,
        line.p0.x,
        line.p0.y,
        line.p1.x,
        line.p1.y,
        line.color.to_hex(),
        line.color.alpha_f64(),
        line.width_px
    );
}

fn write_rect(out: &mut String, rect: &DrawRect) {
    let fill_attr = rect.fill.map_or_else(
        || r#"fill="none""#.to_string(),
        |c| format!(r#"fill="{}" fill-opacity="{:.3}""#, c.to_hex(), c.alpha_f64()),
    );
    let stroke_attr = rect.stroke.map_or_else(
        || r#"stroke="none""#.to_string(),
        |(c, w, style)| {
            let dash = match style {
                LineStyle::Solid => "",
                LineStyle::Dashed => r#" stroke-dasharray="6,3""#,
                LineStyle::DashDot => r#" stroke-dasharray="6,2.5,1.5,2.5""#,
                LineStyle::Dotted => r#" stroke-dasharray="2,3""#,
            };
            format!(
                r#"stroke="{}" stroke-opacity="{:.3}" stroke-width="{w:.2}"{dash}"#,
                c.to_hex(),
                c.alpha_f64()
            )
        },
    );
    let _ = writeln!(
        out,
        r#"    <rect x="{:.2}" y="{:.2}" width="{:.2}" height="{:.2}" {fill_attr} {stroke_attr}/>"#,
        rect.rect.x, rect.rect.y, rect.rect.width, rect.rect.height
    );
}

fn write_label(out: &mut String, label: &DrawLabel) {
    let anchor = if label.centered { "middle" } else { "start" };
    let _ = writeln!(
        out,
        r#"    <text x="{:.2}" y="{:.2}" fill="{}" font-family="sans-serif" font-size="{:.1}" text-anchor="{anchor}" dominant-baseline="central">{}</text>"#,
        label.pos.x,
        label.pos.y,
        label.color.to_hex(),
        label.size_px,
        escape_xml(&label.text)
    );
}

fn escape_xml(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{PaperPreset, SampleModel};

    #[test]
    fn split_preview_renders_both_3d_and_2d_scenes() {
        let mut ctrl = AppController::default();
        ctrl.load_sample(SampleModel::LPrism);
        ctrl.set_paper_preset(PaperPreset::Letter);

        let svg = render_split_preview_svg(&mut ctrl, 1280.0, 720.0);
        assert!(svg.contains(r#"id="clip3d""#));
        assert!(svg.contains(r#"id="clip2d""#));
        assert!(svg.contains("<polygon "));
        assert!(svg.contains("Seite 1 (216×279 mm)"));
    }

    #[test]
    fn controller_supports_scale_and_undo_redo() {
        let mut ctrl = AppController::default();
        ctrl.load_sample(SampleModel::Cube);
        let before = ctrl.document().config.scale;
        ctrl.apply_target_height_mm(80.0);
        assert!((ctrl.document().config.scale - 2.0).abs() < 1e-6);

        ctrl.undo();
        assert!((ctrl.document().config.scale - before).abs() < 1e-6);

        ctrl.redo();
        assert!((ctrl.document().config.scale - 2.0).abs() < 1e-6);
    }

    #[test]
    fn interactive_cut_join_and_bidirectional_hover_highlight_sync() {
        let mut ctrl = AppController::default();
        ctrl.load_sample(SampleModel::Cube);
        let vp_3d = Rect2::new(0.0, 0.0, 600.0, 600.0);
        let vp_2d = Rect2::new(600.0, 0.0, 600.0, 600.0);
        ctrl.fit_2d_camera(vp_2d);
        ctrl.set_tool(crate::ToolMode::CutJoin);

        // Hover over a 2D cut edge -> both 2D partner segments AND the 3D edge must highlight!
        let cut_edge_mid = {
            let pat = ctrl.document().pattern.as_ref().expect("pattern");
            let island = &pat.islands[0];
            let edge = island
                .edges
                .iter()
                .find(|e| e.kind == foldcraft_core::PatternEdgeKind::Cut)
                .expect("cut edge");
            let mid_mm = (island.to_sheet(edge.p0) + island.to_sheet(edge.p1)) * 0.5;
            ctrl.camera_2d.mm_to_screen(mid_mm, vp_2d)
        };

        ctrl.hover_2d(cut_edge_mid, vp_2d);
        let hovered_eid = ctrl.interaction.hovered_edge.expect("must pick 2D cut edge");
        let (scene_3d, scene_2d) = ctrl.build_scenes(vp_3d, vp_2d);
        assert_eq!(scene_3d.highlight_lines.len(), 1, "3D edge must highlight");
        assert_eq!(
            scene_2d.highlight_lines.len(),
            5,
            "2D CutJoin hover must highlight both partner cut edges (2) + green edge-to-edge arrow (3)"
        );

        // Clicking that cut edge in CutJoin mode joins it!
        ctrl.click_2d(cut_edge_mid, vp_2d);
        assert!(
            ctrl.document()
                .pattern
                .as_ref()
                .expect("pattern")
                .joined_edges
                .contains(&hovered_eid),
            "clicked cut edge should become joined"
        );
    }

    #[test]
    fn island_drag_commits_single_undo_step() {
        let mut ctrl = AppController::default();
        ctrl.load_sample(SampleModel::Cube);
        let vp_2d = Rect2::new(0.0, 0.0, 600.0, 600.0);
        ctrl.fit_2d_camera(vp_2d);
        ctrl.set_tool(crate::ToolMode::MoveRotateIsland);

        let start_px = {
            let pat = ctrl.document().pattern.as_ref().expect("pattern");
            let face = &pat.islands[0].faces[0];
            let tri = pat.islands[0].face_sheet_vertices(face);
            let center_mm = (tri[0] + tri[1] + tri[2]) * (1.0 / 3.0);
            ctrl.camera_2d.mm_to_screen(center_mm, vp_2d)
        };

        let undo_before = ctrl.engine.undo_labels().len();
        assert!(ctrl.begin_island_drag(start_px, vp_2d, false));
        // Multiple intermediate frames during drag must not spam undo history
        ctrl.update_island_drag(start_px + foldcraft_math::Vec2::new(15.0, 10.0), vp_2d);
        ctrl.update_island_drag(start_px + foldcraft_math::Vec2::new(35.0, 20.0), vp_2d);
        assert_eq!(ctrl.engine.undo_labels().len(), undo_before);

        // Releasing mouse commits exactly ONE Undo entry
        ctrl.commit_island_drag();
        assert_eq!(ctrl.engine.undo_labels().len(), undo_before + 1);
    }

    #[test]
    fn navigate_mode_bidirectional_3d_2d_island_selection_highlights_connected_faces() {
        let mut ctrl = AppController::default();
        ctrl.load_sample(SampleModel::Icosahedron);
        ctrl.set_unfold_strategy(foldcraft_core::UnfoldStrategy::Strips);
        assert_eq!(ctrl.interaction.tool, crate::ToolMode::Navigate);

        let vp_3d = Rect2::new(0.0, 0.0, 600.0, 600.0);
        let vp_2d = Rect2::new(600.0, 0.0, 600.0, 600.0);
        ctrl.fit_2d_camera(vp_2d);

        let island_count = ctrl
            .document()
            .pattern
            .as_ref()
            .expect("pattern")
            .islands
            .len();
        assert!(
            island_count >= 2,
            "strips unfold should produce multiple islands for selection test"
        );

        // 1. Click a visible 3D triangle -> selects its entire connected island in 3D & 2D
        let scene_3d_initial = ctrl.build_scene_3d_for_viewport(vp_3d);
        let front_tri = scene_3d_initial
            .triangles
            .last()
            .expect("front-most projected 3D triangle");
        let tri_center_3d =
            (front_tri.points[0] + front_tri.points[1] + front_tri.points[2]) * (1.0 / 3.0);

        ctrl.click_3d(tri_center_3d, vp_3d, &scene_3d_initial);
        let selected_from_3d = ctrl
            .interaction
            .selected_island
            .expect("clicking 3D face in Navigate must select its connected island");

        let (scene_3d_sel, scene_2d_sel) = ctrl.build_scenes(vp_3d, vp_2d);
        assert!(
            scene_3d_sel
                .edge_lines
                .iter()
                .any(|l| l.color == crate::palette::ISLAND_SELECT_TINT_3D),
            "selected island in 3D must render a sky-blue border outline"
        );
        assert!(
            scene_2d_sel
                .lines
                .iter()
                .any(|l| l.color == crate::palette::SELECTION_BORDER),
            "selected island in 2D must render a sky-blue contour outline"
        );

        // 2. Click a different island in 2D -> switches selection & highlights it in 3D too
        let other_island_id = ctrl
            .document()
            .pattern
            .as_ref()
            .expect("pattern")
            .islands
            .iter()
            .find(|i| i.id != selected_from_3d)
            .expect("second island")
            .id;
        let other_center_2d = {
            let pat = ctrl.document().pattern.as_ref().expect("pattern");
            let island = pat
                .islands
                .iter()
                .find(|i| i.id == other_island_id)
                .expect("island");
            let tri = island.face_sheet_vertices(&island.faces[0]);
            let center_mm = (tri[0] + tri[1] + tri[2]) * (1.0 / 3.0);
            ctrl.camera_2d.mm_to_screen(center_mm, vp_2d)
        };

        ctrl.click_2d(other_center_2d, vp_2d);
        assert_eq!(ctrl.interaction.selected_island, Some(other_island_id));

        // 3. Clicking empty background clears selection
        ctrl.click_2d(foldcraft_math::Vec2::new(602.0, 2.0), vp_2d);
        assert_eq!(ctrl.interaction.selected_island, None);
    }

    #[test]
    fn navigate_mode_direct_2d_piece_drag_moves_island_and_falls_back_on_background() {
        let mut ctrl = AppController::default();
        ctrl.load_sample(SampleModel::Cube);
        assert_eq!(ctrl.interaction.tool, crate::ToolMode::Navigate);

        let vp_2d = Rect2::new(0.0, 0.0, 600.0, 600.0);
        ctrl.fit_2d_camera(vp_2d);

        // Dragging empty background returns false so 2D camera pan can handle it
        assert!(!ctrl.begin_island_drag(foldcraft_math::Vec2::new(2.0, 2.0), vp_2d, false));

        // Dragging directly on an island in Navigate mode grabs, moves, and commits 1 Undo step
        let (start_px, initial_tx) = {
            let pat = ctrl.document().pattern.as_ref().expect("pattern");
            let island = &pat.islands[0];
            let tri = island.face_sheet_vertices(&island.faces[0]);
            let center_mm = (tri[0] + tri[1] + tri[2]) * (1.0 / 3.0);
            (ctrl.camera_2d.mm_to_screen(center_mm, vp_2d), island.transform.translation)
        };

        let undo_before = ctrl.engine.undo_labels().len();
        assert!(ctrl.begin_island_drag(start_px, vp_2d, false));
        assert_eq!(ctrl.interaction.selected_island, Some(0));

        let end_px = start_px + foldcraft_math::Vec2::new(40.0, 25.0);
        ctrl.update_island_drag(end_px, vp_2d);
        let live_scene_2d = ctrl.build_scene_2d_for_viewport(vp_2d);
        assert!(live_scene_2d.triangles.len() >= 12);

        ctrl.commit_island_drag();
        assert_eq!(ctrl.engine.undo_labels().len(), undo_before + 1);
        let final_tx = ctrl
            .document()
            .pattern
            .as_ref()
            .expect("pattern")
            .islands[0]
            .transform
            .translation;
        assert!(
            final_tx.distance(initial_tx) > 1.0,
            "island should have moved on the 2D sheet"
        );
    }

    #[test]
    fn edit_flaps_renders_pepakura_arrows_and_supports_marquee_multi_select_swap() {
        let mut ctrl = AppController::default();
        ctrl.load_sample(SampleModel::Icosahedron);
        ctrl.set_unfold_strategy(foldcraft_core::UnfoldStrategy::Strips);
        ctrl.set_tool(crate::ToolMode::EditFlaps);

        let vp_3d = Rect2::new(0.0, 0.0, 600.0, 600.0);
        let vp_2d = Rect2::new(600.0, 0.0, 600.0, 600.0);
        ctrl.fit_2d_camera(vp_2d);

        // 1. Hovering directly inside a 2D glue flap trapezoid picks its cut seam and renders
        //    Pepakura directional arrows in BOTH 2D and 3D!
        let (flap_center_px, flap_eid) = {
            let pat = ctrl.document().pattern.as_ref().expect("pattern");
            let (island, flap) = pat
                .islands
                .iter()
                .find_map(|i| i.flaps.first().map(|f| (i, f)))
                .expect("at least one flap");
            let c_mm = (flap.polygon[0] + flap.polygon[1] + flap.polygon[2] + flap.polygon[3]) * 0.25;
            (
                ctrl.camera_2d.mm_to_screen(island.to_sheet(c_mm), vp_2d),
                flap.mesh_edge_id,
            )
        };

        ctrl.hover_2d(flap_center_px, vp_2d);
        assert_eq!(ctrl.interaction.hovered_edge, Some(flap_eid));

        let (scene_3d, scene_2d) = ctrl.build_scenes(vp_3d, vp_2d);
        // 3D must show ONLY the hovered seam line (no 3D flap arrows — arrows are 2D-only!)
        assert_eq!(
            scene_3d.highlight_lines.len(),
            1,
            "3D EditFlaps hover must highlight only the seam without 3D arrows"
        );
        // 2D highlight_lines must include both partner cut edges (2) + red edge-to-edge arrow (3) = 5
        assert_eq!(
            scene_2d
                .highlight_lines
                .iter()
                .filter(|l| l.color == crate::palette::ACTION_CUT_PREVIEW)
                .count(),
            5,
            "2D EditFlaps hover must render both partner edges + edge-to-edge connector arrow"
        );

        // 2. Dragging a 2D marquee box across the entire 2D viewport multi-selects multiple flaps
        ctrl.begin_flap_marquee(foldcraft_math::Vec2::new(605.0, 5.0));
        ctrl.update_flap_marquee(foldcraft_math::Vec2::new(1195.0, 595.0));
        assert!(ctrl.interaction.marquee_rect_2d.is_some());
        ctrl.commit_flap_marquee(vp_2d, false);
        assert!(
            ctrl.interaction.selected_flap_edges.len() >= 2,
            "2D marquee box should select multiple cut seams/flaps"
        );

        // Both 3D and 2D scenes must render amber FLAP_SELECTED highlights & arrows
        let (sel_3d, sel_2d) = ctrl.build_scenes(vp_3d, vp_2d);
        assert!(
            sel_3d
                .highlight_lines
                .iter()
                .any(|l| l.color == crate::palette::FLAP_SELECTED)
        );
        assert!(
            sel_2d
                .highlight_lines
                .iter()
                .any(|l| l.color == crate::palette::FLAP_SELECTED)
        );

        // 3. Applying SwapSide swaps all selected flaps in one Undo step
        let undo_before = ctrl.engine.undo_labels().len();
        ctrl.apply_multi_flap_action(foldcraft_core::MultiFlapAction::SwapSide);
        assert_eq!(ctrl.engine.undo_labels().len(), undo_before + 1);
    }

    #[test]
    fn direct_save_overwrites_with_latest_edits_and_persists_recent_files() {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("time")
            .as_nanos();
        let tmp_dir = std::env::temp_dir().join(format!("foldcraft_save_test_{unique}"));
        std::fs::create_dir_all(&tmp_dir).expect("mkdir");
        let recent_store = tmp_dir.join("recent_files.txt");
        let proj_a = tmp_dir.join("alpha.foldcraft");
        let proj_b = tmp_dir.join("beta.foldcraft");

        let mut ctrl = AppController::default();
        ctrl.set_recent_files_store_path(Some(recent_store.clone()));
        assert_eq!(ctrl.recent_files(), &[] as &[std::path::PathBuf]);
        // Before saving anywhere, save_current_project reports Ok(false) (needs Save As)
        assert_eq!(ctrl.save_current_project(), Ok(false));

        // Initial Save As sets current_project_path and records recent file
        ctrl.save_project_file(&proj_a).expect("save alpha");
        assert_eq!(ctrl.current_project_path.as_deref(), Some(proj_a.as_path()));
        assert_eq!(ctrl.recent_files(), std::slice::from_ref(&proj_a));

        // Make new edits AFTER initial save (local Cut + island rotate)
        let joined_edge = *ctrl
            .document()
            .pattern
            .as_ref()
            .expect("pat")
            .joined_edges
            .iter()
            .next()
            .expect("joined");
        ctrl.toggle_edge_seam(joined_edge);
        ctrl.interaction.selected_island = Some(0);
        ctrl.rotate_selected_island_deg(30.0);
        let expected_islands = ctrl.document().pattern.as_ref().expect("pat").islands.len();
        let expected_rot = ctrl.document().pattern.as_ref().expect("pat").islands[0]
            .transform
            .rotation_rad;

        // Direct "Speichern" (save_current_project) must overwrite proj_a without dialog
        assert_eq!(ctrl.save_current_project(), Ok(true));

        // Save a second file so MRU ordering has [proj_b, proj_a]
        ctrl.save_project_file(&proj_b).expect("save beta");
        assert_eq!(ctrl.recent_files(), &[proj_b.clone(), proj_a.clone()]);

        // Fresh controller loads recent files from disk and reopens proj_a with latest edits!
        let mut ctrl2 = AppController::default();
        ctrl2.set_recent_files_store_path(Some(recent_store.clone()));
        assert_eq!(ctrl2.recent_files(), &[proj_b.clone(), proj_a.clone()]);

        ctrl2.open_recent_file(&proj_a).expect("open alpha");
        let pat2 = ctrl2.document().pattern.as_ref().expect("reloaded pat");
        assert_eq!(pat2.islands.len(), expected_islands);
        assert!(pat2.cut_edges.contains(&joined_edge));
        assert!((pat2.islands[0].transform.rotation_rad - expected_rot).abs() < 1e-6);
        // Opening alpha moved it back to top of MRU
        assert_eq!(ctrl2.recent_files(), &[proj_a.clone(), proj_b.clone()]);

        // Deleting beta and trying to open it from recent auto-prunes it cleanly
        std::fs::remove_file(&proj_b).expect("remove beta");
        assert!(ctrl2.open_recent_file(&proj_b).is_err());
        assert_eq!(ctrl2.recent_files(), std::slice::from_ref(&proj_a));

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn knife_tool_preview_and_one_click_bisect_split_oversized_island() {
        let mut ctrl = AppController::default();
        ctrl.load_sample(crate::SampleModel::Cube);
        ctrl.apply_target_height_mm(300.0);

        let vp_3d = Rect2::new(0.0, 0.0, 600.0, 600.0);
        let vp_2d = Rect2::new(600.0, 0.0, 600.0, 600.0);
        let _ = ctrl.build_scenes(vp_3d, vp_2d);

        // 300mm cube net is way larger than a single A4 page
        assert!(ctrl.is_island_oversized_for_page(0));

        // 1. Live KnifeCut drag preview with 15° snap renders dashed preview line in Scene2D
        ctrl.set_tool(crate::ToolMode::KnifeCut);
        ctrl.begin_knife_cut(foldcraft_math::Vec2::new(700.0, 200.0));
        ctrl.update_knife_cut(foldcraft_math::Vec2::new(820.0, 206.0), true);
        let (_, scene_2d) = ctrl.build_scenes(vp_3d, vp_2d);
        assert!(
            scene_2d
                .highlight_lines
                .iter()
                .any(|l| l.color == crate::palette::ACTION_CUT_PREVIEW
                    && l.style == crate::LineStyle::Dashed),
            "active knife drag must render dashed crimson preview cut line"
        );
        ctrl.cancel_knife_cut();
        assert!(!ctrl.is_dragging_knife());

        // 2. 1-click vertical bisect splits selected oversized island cleanly
        let before = ctrl.document().pattern.as_ref().expect("pat").islands.len();
        ctrl.interaction.selected_island = Some(0);
        ctrl.split_selected_island_bisect(true);
        let after = ctrl.document().pattern.as_ref().expect("pat").islands.len();
        assert!(
            after > before,
            "1-click vertical bisect should split oversized island (before={before}, after={after})"
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn multi_island_marquee_group_drag_and_green_rotation_handle_work() {
        let mut ctrl = AppController::default();
        ctrl.load_sample(SampleModel::Icosahedron);
        ctrl.set_unfold_strategy(foldcraft_core::UnfoldStrategy::Strips);
        let island_count = ctrl.document().pattern.as_ref().expect("pat").islands.len();
        assert!(
            island_count >= 2,
            "strips mode on icosahedron should yield multiple islands"
        );

        let vp_3d = Rect2::new(0.0, 0.0, 600.0, 600.0);
        let vp_2d = Rect2::new(600.0, 0.0, 600.0, 600.0);
        ctrl.fit_2d_camera(vp_2d);

        // 1. Left-drag marquee box across the 2D viewport selects all islands inside
        ctrl.begin_island_marquee(foldcraft_math::Vec2::new(605.0, 5.0));
        ctrl.update_island_marquee(foldcraft_math::Vec2::new(1195.0, 595.0));
        assert!(ctrl.is_dragging_island_marquee());
        let (_, marquee_scene) = ctrl.build_scenes(vp_3d, vp_2d);
        assert!(
            marquee_scene
                .overlay_rects
                .iter()
                .any(|r| r.fill == Some(crate::palette::ISLAND_MARQUEE_FILL)),
            "active island marquee must render sky-blue selection box"
        );
        ctrl.commit_island_marquee(vp_2d, false);
        assert!(!ctrl.is_dragging_island_marquee());
        let selected = ctrl.interaction.all_selected_islands();
        assert_eq!(
            selected.len(),
            island_count,
            "marquee over full 2D viewport should select all islands"
        );

        // 2. Every selected island renders a green rotation handle circle
        let (_, sel_scene) = ctrl.build_scenes(vp_3d, vp_2d);
        assert_eq!(
            sel_scene.overlay_circles.len(),
            island_count,
            "every selected island must render its green rotation handle dot"
        );
        assert!(
            sel_scene
                .overlay_circles
                .iter()
                .all(|c| c.fill == Some(crate::palette::ROTATE_HANDLE_FILL))
        );

        // 3. Dragging one of the selected islands moves ALL selected islands in 1 atomic Undo step
        let start_positions: Vec<foldcraft_math::Vec2> = ctrl
            .document()
            .pattern
            .as_ref()
            .expect("pat")
            .islands
            .iter()
            .map(|i| i.transform.translation)
            .collect();
        let grab_px = {
            let pat = ctrl.document().pattern.as_ref().expect("pat");
            let island = &pat.islands[0];
            let tri = island.face_sheet_vertices(&island.faces[0]);
            let c_mm = (tri[0] + tri[1] + tri[2]) * (1.0 / 3.0);
            ctrl.camera_2d.mm_to_screen(c_mm, vp_2d)
        };
        let undo_before = ctrl.engine.undo_labels().len();
        assert!(ctrl.begin_island_drag(grab_px, vp_2d, false));
        assert!(!ctrl.is_rotating_island());
        ctrl.update_island_drag(grab_px + foldcraft_math::Vec2::new(35.0, 20.0), vp_2d);
        ctrl.commit_island_drag();
        assert!(!ctrl.is_dragging_island());
        assert_eq!(ctrl.engine.undo_labels().len(), undo_before + 1);
        for (idx, island) in ctrl
            .document()
            .pattern
            .as_ref()
            .expect("pat")
            .islands
            .iter()
            .enumerate()
        {
            assert!(
                island.transform.translation.distance(start_positions[idx]) > 1.0,
                "island {idx} should have moved with the multi-selection group"
            );
        }

        // 4. Hovering and dragging the green rotation handle rotates ALL selected islands cleanly
        let handle_px = {
            let pat = ctrl.document().pattern.as_ref().expect("pat");
            let island = &pat.islands[0];
            crate::island_rotation_handle_screen_pos(island, island.transform, &ctrl.camera_2d, vp_2d)
                .expect("rotation handle")
                .1
        };
        ctrl.hover_2d(handle_px, vp_2d);
        assert_eq!(ctrl.interaction.hovered_rotate_handle, Some(0));

        let start_rots: Vec<f64> = ctrl
            .document()
            .pattern
            .as_ref()
            .expect("pat")
            .islands
            .iter()
            .map(|i| i.transform.rotation_rad)
            .collect();
        assert!(ctrl.begin_island_drag(handle_px, vp_2d, false));
        assert!(
            ctrl.is_rotating_island(),
            "grabbing the green handle must automatically enter rotation mode"
        );
        ctrl.update_island_drag_ex(handle_px + foldcraft_math::Vec2::new(60.0, 40.0), vp_2d, true);
        ctrl.commit_island_drag();
        assert!(!ctrl.is_dragging_island());
        for (idx, island) in ctrl
            .document()
            .pattern
            .as_ref()
            .expect("pat")
            .islands
            .iter()
            .enumerate()
        {
            assert!(
                (island.transform.rotation_rad - start_rots[idx]).abs() > 0.05,
                "island {idx} should have rotated via green handle"
            );
        }
    }

    #[test]
    fn autosave_before_major_change_and_align_distribute_work() {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("time")
            .as_nanos();
        let tmp_dir = std::env::temp_dir().join(format!("foldcraft_autosave_{unique}"));
        std::fs::create_dir_all(&tmp_dir).expect("mkdir");
        let autosave = tmp_dir.join("autosave.foldcraft");

        let mut ctrl = AppController::default();
        ctrl.set_autosave_path(Some(autosave.clone()));
        ctrl.load_sample(SampleModel::Icosahedron);
        ctrl.set_unfold_strategy(foldcraft_core::UnfoldStrategy::Strips);
        ctrl.engine.mark_saved();
        assert!(!ctrl.is_dirty());

        // Select 3 islands and make an edit (makes document dirty)
        let ids: Vec<usize> = ctrl
            .document()
            .pattern
            .as_ref()
            .expect("pat")
            .islands
            .iter()
            .take(3)
            .map(|i| i.id)
            .collect();
        assert!(ids.len() >= 2);
        ctrl.interaction.selected_islands = ids.iter().copied().collect();
        ctrl.interaction.selected_island = Some(ids[0]);
        ctrl.align_selected_islands(crate::IslandAlignMode::Left);
        assert!(ctrl.is_dirty());

        // Verify all selected islands share the exact same left sheet X coordinate
        let left_xs: Vec<f64> = ids
            .iter()
            .map(|&id| {
                ctrl.document()
                    .pattern
                    .as_ref()
                    .expect("pat")
                    .islands
                    .iter()
                    .find(|i| i.id == id)
                    .expect("island")
                    .sheet_bbox()
                    .min
                    .x
            })
            .collect();
        for x in &left_xs {
            assert!((x - left_xs[0]).abs() < 1e-6);
        }

        // Trigger a major operation (load_sample) -> autosave backup MUST be written!
        assert!(!ctrl.has_autosave());
        ctrl.load_sample(SampleModel::Tetrahedron);
        assert!(ctrl.has_autosave());

        // Restoring autosave brings back the Icosahedron edit
        ctrl.restore_autosave().expect("restore autosave");
        assert!(ctrl.document().name.contains("Ikosaeder"));

        // Longest-edge horizontal alignment rotates cleanly with 1 Undo step
        ctrl.interaction.selected_island = Some(0);
        ctrl.interaction.selected_islands.clear();
        ctrl.interaction.selected_islands.insert(0);
        ctrl.rotate_selected_island_deg(37.0);
        ctrl.align_selected_island_to_longest_edge();
        let longest_dir = {
            let pat = ctrl.document().pattern.as_ref().expect("pat");
            let island = &pat.islands[0];
            island
                .edges
                .iter()
                .filter(|e| e.kind == foldcraft_core::PatternEdgeKind::Cut)
                .map(|e| {
                    let d = island.to_sheet(e.p1) - island.to_sheet(e.p0);
                    (d.length_sq(), d)
                })
                .max_by(|a, b| a.0.total_cmp(&b.0))
                .expect("longest cut edge")
                .1
        };
        assert!(
            longest_dir.y.abs() < 1e-5,
            "longest cut edge should be horizontal after align (dir={longest_dir:?})"
        );

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }
}




