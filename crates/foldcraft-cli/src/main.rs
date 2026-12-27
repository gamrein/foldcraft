#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used, clippy::panic))]

//! Headless CLI for FoldCraft.
//!
//! Drives the exact same `CommandEngine` as the desktop application for
//! batch unfolding (SVG & multi-page PDF), mesh inspection, sample generation,
//! split-view preview rendering, and regression testing.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use foldcraft_core::{Command, CommandEngine, FlapSideRule, Mesh, UnfoldStrategy, primitives};
use foldcraft_io::{
    PdfExportOptions, SvgExportOptions, load_mesh_file, load_project_file, obj, save_project_file,
    stl, write_pdf_file_with_materials, write_svg_file_with_materials,
};
use foldcraft_viewport::{AppController, SampleModel, render_split_preview_svg};

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}

fn run(args: &[String]) -> Result<(), String> {
    let Some(subcommand) = args.first().map(String::as_str) else {
        print_usage();
        return Ok(());
    };

    match subcommand {
        "-h" | "--help" | "help" => {
            print_usage();
            Ok(())
        }
        "-V" | "--version" => {
            println!("foldcraft {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        "inspect" => cmd_inspect(&args[1..]),
        "unfold" => cmd_unfold(&args[1..]),
        "sample" => cmd_sample(&args[1..]),
        "preview" => cmd_preview(&args[1..]),
        other => Err(format!(
            "unknown subcommand '{other}'. Run `foldcraft --help` for usage."
        )),
    }
}

#[derive(Debug)]
#[allow(clippy::struct_excessive_bools)]
struct ExportCliParams {
    scale: Option<f64>,
    height_mm: Option<f64>,
    flap_width_mm: Option<f64>,
    min_flap_edge_mm: Option<f64>,
    cad_thin_mm: Option<f64>,
    cutout_clearance_mm: Option<f64>,
    paper_thickness_mm: Option<f64>,
    auto_contact_flaps: bool,
    avoid_cardboard_flaps: bool,
    separate_backing_sheets: bool,
    group_identical_islands: bool,
    page_dims_mm: Option<(f64, f64)>,
    margin_mm: Option<f64>,
    fold_threshold_deg: Option<f64>,
    bleed_mm: Option<f64>,
    color_flaps: bool,
    strategy: UnfoldStrategy,
    max_bend_deg: Option<f64>,
    min_strip_width_mm: Option<f64>,
    small_island_max_mm: Option<f64>,
    small_island_max_cells: Option<usize>,
    flap_side: FlapSideRule,
    auto_align: bool,
    svg_opts: SvgExportOptions,
    pdf_opts: PdfExportOptions,
}

impl Default for ExportCliParams {
    fn default() -> Self {
        Self {
            scale: None,
            height_mm: None,
            flap_width_mm: None,
            min_flap_edge_mm: None,
            cad_thin_mm: None,
            cutout_clearance_mm: None,
            paper_thickness_mm: None,
            auto_contact_flaps: true,
            avoid_cardboard_flaps: true,
            separate_backing_sheets: true,
            group_identical_islands: false,
            page_dims_mm: None,
            margin_mm: None,
            fold_threshold_deg: None,
            bleed_mm: None,
            color_flaps: false,
            strategy: UnfoldStrategy::Compact,
            max_bend_deg: None,
            min_strip_width_mm: None,
            small_island_max_mm: None,
            small_island_max_cells: None,
            flap_side: FlapSideRule::Auto,
            auto_align: true,
            svg_opts: SvgExportOptions::default(),
            pdf_opts: PdfExportOptions::default(),
        }
    }
}

fn cmd_inspect(args: &[String]) -> Result<(), String> {
    let input = args
        .first()
        .ok_or_else(|| "usage: foldcraft inspect <input.obj|stl|foldcraft>".to_string())?;
    let path = Path::new(input);
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .map_or_default(str::to_ascii_lowercase);
    let mesh = if ext == "foldcraft" {
        load_project_file(path)
            .map_err(|e| format!("failed to load project '{input}': {e}"))?
            .mesh
            .ok_or_else(|| "project file contains no 3D mesh".to_string())?
    } else {
        std::sync::Arc::new(
            load_mesh_file(path).map_err(|e| format!("failed to load '{input}': {e}"))?,
        )
    };
    let stats = mesh.stats();
    let size = stats.bbox.size();
    let mat_count = mesh.materials().len();
    let tex_count = mesh
        .materials()
        .iter()
        .filter(|m| m.diffuse_texture.is_some())
        .count();

    let mut engine = CommandEngine::default();
    engine
        .execute(Command::LoadMesh {
            name: file_stem_name(path),
            mesh: std::sync::Arc::unwrap_or_clone(mesh),
        })
        .map_err(|e| e.to_string())?;
    engine
        .execute(Command::UnfoldAll)
        .map_err(|e| e.to_string())?;

    let pattern = engine
        .document()
        .pattern
        .as_ref()
        .ok_or_else(|| "unfold did not produce a pattern".to_string())?;

    println!("File:          {input}");
    println!("Vertices:      {}", stats.vertex_count);
    println!("Triangles:     {}", stats.face_count);
    println!(
        "Edges:         {} (mountain={}, valley={}, flat={}, boundary={})",
        stats.edge_count,
        stats.mountain_edge_count,
        stats.valley_edge_count,
        stats.flat_edge_count,
        stats.boundary_edge_count
    );
    println!("Materials:     {mat_count} ({tex_count} textured)");
    println!(
        "Bounding Box:  {:.3} x {:.3} x {:.3} (model units)",
        size.x, size.y, size.z
    );
    println!("Surface Area:  {:.3} sq units", stats.surface_area);
    println!(
        "Auto-Unfold:   {} island(s), {} flap(s), {} joined edge(s), {} cut edge(s)",
        pattern.islands.len(),
        pattern.total_flap_count(),
        pattern.joined_edges.len(),
        pattern.cut_edges.len()
    );
    Ok(())
}

fn cmd_unfold(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err(
            "usage: foldcraft unfold <input.obj|stl|foldcraft> -o <output.svg|pdf|foldcraft> [OPTIONS]"
                .to_string(),
        );
    }

    let mut input_path: Option<PathBuf> = None;
    let mut output_path: Option<PathBuf> = None;
    let mut params = ExportCliParams::default();

    let mut i = 0;
    while i < args.len() {
        if let Some(consumed) = parse_common_export_flag(args, i, &mut output_path, &mut params)? {
            i += consumed;
            continue;
        }
        let token = args[i].as_str();
        if token.starts_with('-') {
            return Err(format!("unknown flag '{token}'"));
        }
        if input_path.is_none() {
            input_path = Some(PathBuf::from(token));
        } else {
            return Err(format!("unexpected positional argument '{token}'"));
        }
        i += 1;
    }

    let input = input_path.ok_or_else(|| "missing input 3D model path".to_string())?;
    let output = output_path.unwrap_or_else(|| input.with_extension("svg"));
    let in_ext = input
        .extension()
        .and_then(|s| s.to_str())
        .map_or_default(str::to_ascii_lowercase);

    if in_ext == "foldcraft" {
        let doc = load_project_file(&input)
            .map_err(|e| format!("failed to load project '{}': {e}", input.display()))?;
        return export_existing_document(&doc, &output, &params);
    }

    let mesh = load_mesh_file(&input)
        .map_err(|e| format!("failed to load '{}': {e}", input.display()))?;
    let name = file_stem_name(&input);

    unfold_and_export(mesh, &name, &output, &params)
}

fn cmd_sample(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err(
            "usage: foldcraft sample <cube|textured-cube|tetrahedron|pyramid|icosahedron|l-prism> -o <out.svg|pdf|obj|stl|foldcraft> [OPTIONS]"
                .to_string(),
        );
    }

    let shape = args[0].as_str();
    let mut output_path: Option<PathBuf> = None;
    let mut size: f64 = 50.0;
    let mut params = ExportCliParams::default();

    let mut i = 1;
    while i < args.len() {
        if args[i] == "--size" {
            let val = args
                .get(i + 1)
                .ok_or_else(|| "missing number after --size".to_string())?;
            size = val
                .parse::<f64>()
                .map_err(|_| format!("invalid --size value '{val}'"))?;
            i += 2;
            continue;
        }
        if let Some(consumed) = parse_common_export_flag(args, i, &mut output_path, &mut params)? {
            i += consumed;
            continue;
        }
        return Err(format!("unknown flag '{}'", args[i]));
    }

    let mesh = build_sample_mesh(shape, size)?;
    let output = output_path.unwrap_or_else(|| PathBuf::from(format!("{shape}.svg")));
    let ext = output
        .extension()
        .and_then(|s| s.to_str())
        .map_or_default(str::to_ascii_lowercase);

    match ext.as_str() {
        "obj" => {
            obj::write_obj_with_materials(&output, &mesh, shape)
                .map_err(|e| format!("failed to write OBJ: {e}"))?;
            println!("Wrote 3D sample OBJ to {}", output.display());
            Ok(())
        }
        "stl" => {
            let bytes = stl::mesh_to_stl_binary(&mesh);
            fs::write(&output, bytes).map_err(|e| format!("failed to write STL: {e}"))?;
            println!("Wrote 3D sample binary STL to {}", output.display());
            Ok(())
        }
        "svg" | "pdf" | "foldcraft" | "" => unfold_and_export(mesh, shape, &output, &params),
        other => Err(format!(
            "unsupported sample output extension '.{other}' (expected .svg, .pdf, .obj, .stl, or .foldcraft)"
        )),
    }
}

#[allow(clippy::too_many_lines)]
fn parse_common_export_flag(
    args: &[String],
    idx: usize,
    output_path: &mut Option<PathBuf>,
    params: &mut ExportCliParams,
) -> Result<Option<usize>, String> {
    match args[idx].as_str() {
        "-o" | "--output" => {
            let val = args
                .get(idx + 1)
                .ok_or_else(|| "missing path after -o/--output".to_string())?;
            *output_path = Some(PathBuf::from(val));
            Ok(Some(2))
        }
        "--scale" => {
            params.scale = Some(parse_f64_arg(args, idx + 1, "--scale")?);
            Ok(Some(2))
        }
        "--height-mm" => {
            params.height_mm = Some(parse_f64_arg(args, idx + 1, "--height-mm")?);
            Ok(Some(2))
        }
        "--flap-width" => {
            params.flap_width_mm = Some(parse_f64_arg(args, idx + 1, "--flap-width")?);
            Ok(Some(2))
        }
        "--min-flap-mm" => {
            params.min_flap_edge_mm = Some(parse_f64_arg(args, idx + 1, "--min-flap-mm")?);
            Ok(Some(2))
        }
        "--cad-auto" => {
            params.cad_thin_mm = Some(2.5);
            Ok(Some(1))
        }
        "--cad-thin-mm" => {
            params.cad_thin_mm = Some(parse_f64_arg(args, idx + 1, "--cad-thin-mm")?);
            Ok(Some(2))
        }
        "--cutout-clearance-mm" => {
            params.cutout_clearance_mm =
                Some(parse_f64_arg(args, idx + 1, "--cutout-clearance-mm")?.clamp(0.0, 5.0));
            Ok(Some(2))
        }
        "--paper-thickness-mm" => {
            params.paper_thickness_mm =
                Some(parse_f64_arg(args, idx + 1, "--paper-thickness-mm")?.clamp(0.05, 2.0));
            Ok(Some(2))
        }
        "--no-contact-flaps" => {
            params.auto_contact_flaps = false;
            Ok(Some(1))
        }
        "--allow-cardboard-flaps" => {
            params.avoid_cardboard_flaps = false;
            Ok(Some(1))
        }
        "--no-separate-backing" => {
            params.separate_backing_sheets = false;
            Ok(Some(1))
        }
        "--group-identical" => {
            params.group_identical_islands = true;
            Ok(Some(1))
        }
        "--no-guides" => {
            params.svg_opts.show_assembly_guides = false;
            params.pdf_opts.show_assembly_guides = false;
            Ok(Some(1))
        }
        "--show-cuts" => {
            params.svg_opts.show_cut_lines = true;
            params.pdf_opts.show_cut_lines = true;
            Ok(Some(1))
        }
        "--show-names" => {
            params.svg_opts.show_component_names = true;
            params.pdf_opts.show_component_names = true;
            Ok(Some(1))
        }
        "--margin-mm" => {
            params.margin_mm = Some(parse_f64_arg(args, idx + 1, "--margin-mm")?);
            Ok(Some(2))
        }
        "--fold-threshold-deg" => {
            let deg = parse_f64_arg(args, idx + 1, "--fold-threshold-deg")?;
            params.fold_threshold_deg = Some(deg);
            params.pdf_opts.min_fold_angle_deg = deg;
            Ok(Some(2))
        }
        "--page-size" => {
            let val = args
                .get(idx + 1)
                .ok_or_else(|| "missing preset after --page-size".to_string())?;
            let dims = match val.to_ascii_lowercase().as_str() {
                "a4" => (210.0, 297.0),
                "a3" => (297.0, 420.0),
                "letter" => (215.9, 279.4),
                other => {
                    return Err(format!(
                        "unknown --page-size '{other}' (expected: a4, a3, letter)"
                    ));
                }
            };
            params.page_dims_mm = Some(dims);
            Ok(Some(2))
        }
        "--no-flaps" => {
            params.svg_opts.show_flaps = false;
            params.pdf_opts.show_flaps = false;
            Ok(Some(1))
        }
        "--no-edge-ids" => {
            params.svg_opts.show_edge_ids = false;
            params.pdf_opts.show_edge_ids = false;
            Ok(Some(1))
        }
        "--show-flat" => {
            params.svg_opts.show_flat_edges = true;
            Ok(Some(1))
        }
        "--no-fill" => {
            params.svg_opts.fill_faces = false;
            params.pdf_opts.fill_faces = false;
            Ok(Some(1))
        }
        "--no-labels" => {
            params.svg_opts.show_island_labels = false;
            params.pdf_opts.show_island_labels = false;
            Ok(Some(1))
        }
        "--bleed-mm" => {
            let mm = parse_f64_arg(args, idx + 1, "--bleed-mm")?;
            params.bleed_mm = Some(mm.max(0.0));
            params.svg_opts.bleed_mm = mm.max(0.0);
            params.pdf_opts.bleed_mm = mm.max(0.0);
            Ok(Some(2))
        }
        "--color-flaps" => {
            params.color_flaps = true;
            params.svg_opts.color_flaps = true;
            params.pdf_opts.color_flaps = true;
            Ok(Some(1))
        }
        "--no-textures" => {
            params.svg_opts.show_textures = false;
            params.pdf_opts.show_textures = false;
            Ok(Some(1))
        }
        "--strategy" => {
            let val = args
                .get(idx + 1)
                .ok_or_else(|| "missing value after --strategy".to_string())?;
            params.strategy = UnfoldStrategy::from_str_opt(val).ok_or_else(|| {
                format!(
                    "unknown --strategy '{val}' (expected: compact, strips, rings-z, rings-y, rings-x)"
                )
            })?;
            Ok(Some(2))
        }
        "--max-bend-deg" => {
            let deg = parse_f64_arg(args, idx + 1, "--max-bend-deg")?;
            params.max_bend_deg = Some(deg.clamp(0.0, 180.0));
            Ok(Some(2))
        }
        "--min-strip-width" => {
            let mm = parse_f64_arg(args, idx + 1, "--min-strip-width")?;
            params.min_strip_width_mm = Some(mm.clamp(0.0, 100.0));
            Ok(Some(2))
        }
        "--small-island-mm" => {
            let mm = parse_f64_arg(args, idx + 1, "--small-island-mm")?;
            params.small_island_max_mm = Some(mm.clamp(0.0, 200.0));
            Ok(Some(2))
        }
        "--small-island-cells" => {
            let val = args
                .get(idx + 1)
                .ok_or_else(|| "missing integer after --small-island-cells".to_string())?;
            let n = val
                .parse::<usize>()
                .map_err(|_| format!("invalid --small-island-cells value '{val}'"))?;
            params.small_island_max_cells = Some(n.min(128));
            Ok(Some(2))
        }
        "--flap-side" => {
            let val = args
                .get(idx + 1)
                .ok_or_else(|| "missing value after --flap-side".to_string())?;
            params.flap_side = FlapSideRule::from_str_opt(val).ok_or_else(|| {
                format!("unknown --flap-side '{val}' (expected: auto, top, bottom, per-seam)")
            })?;
            Ok(Some(2))
        }
        "--no-align" => {
            params.auto_align = false;
            Ok(Some(1))
        }
        "--no-reg-marks" => {
            params.pdf_opts.show_registration_marks = false;
            Ok(Some(1))
        }
        "--no-header" => {
            params.pdf_opts.show_header_footer = false;
            Ok(Some(1))
        }
        _ => Ok(None),
    }
}

fn parse_f64_arg(args: &[String], idx: usize, flag: &str) -> Result<f64, String> {
    let val = args
        .get(idx)
        .ok_or_else(|| format!("missing number after {flag}"))?;
    val.parse::<f64>()
        .map_err(|_| format!("invalid {flag} value '{val}'"))
}

fn build_sample_mesh(shape: &str, size: f64) -> Result<Mesh, String> {
    match shape {
        "cube" => primitives::cube(size),
        "textured-cube" => primitives::textured_cube(size),
        "tetrahedron" => primitives::tetrahedron(size),
        "pyramid" => primitives::pyramid(size, size),
        "icosahedron" => primitives::icosahedron(size * 0.5),
        "l-prism" => primitives::l_prism(size * 0.5),
        other => {
            return Err(format!(
                "unknown sample shape '{other}' (expected: cube, textured-cube, tetrahedron, pyramid, icosahedron, l-prism)"
            ));
        }
    }
    .map_err(|e| e.to_string())
}

fn unfold_and_export(
    mesh: Mesh,
    name: &str,
    output: &Path,
    params: &ExportCliParams,
) -> Result<(), String> {
    let mut engine = CommandEngine::default();
    engine
        .execute(Command::LoadMesh {
            name: name.to_string(),
            mesh,
        })
        .map_err(|e| e.to_string())?;

    let mut cfg = engine.document().config;
    if let Some((pw, ph)) = params.page_dims_mm {
        cfg.page_width_mm = pw;
        cfg.page_height_mm = ph;
    }
    if let Some(m) = params.margin_mm {
        cfg.page_margin_mm = m.max(0.0);
    }
    if let Some(bleed) = params.bleed_mm {
        cfg.texture_bleed_mm = bleed.max(0.0);
    }
    cfg.strategy = params.strategy;
    if let Some(bend) = params.max_bend_deg {
        cfg.strip_max_bend_deg = bend;
    }
    if let Some(min_w) = params.min_strip_width_mm {
        cfg.min_strip_width_mm = min_w;
    }
    if let Some(small_mm) = params.small_island_max_mm {
        cfg.small_island_max_mm = small_mm;
    }
    if let Some(small_cells) = params.small_island_max_cells {
        cfg.small_island_max_cells = small_cells;
    }
    cfg.auto_align_islands = params.auto_align;
    cfg.flaps.enabled = params.svg_opts.show_flaps;
    cfg.flaps.color_flaps = params.color_flaps;
    cfg.flaps.side_rule = params.flap_side;
    if let Some(w) = params.flap_width_mm {
        cfg.flaps.width_mm = w.max(0.0);
    }
    if let Some(min_e) = params.min_flap_edge_mm {
        cfg.flaps.min_edge_length_mm = min_e.max(0.0);
    }
    if let Some(clr) = params.cutout_clearance_mm {
        cfg.cutout_clearance_mm = clr.clamp(0.0, 5.0);
    }
    if let Some(pt) = params.paper_thickness_mm {
        cfg.paper_thickness_mm = pt.clamp(0.05, 2.0);
    }
    cfg.flaps.auto_contact_flaps = params.auto_contact_flaps;
    cfg.flaps.avoid_cardboard_flaps = params.avoid_cardboard_flaps;
    cfg.separate_backing_sheets = params.separate_backing_sheets;
    cfg.group_identical_islands = params.group_identical_islands;
    if let Some(max_t) = params.cad_thin_mm {
        if let Some(s) = params.scale {
            engine.set_scale_without_unfold(s);
        }
        engine
            .execute(Command::AutoDetectCadComponents {
                max_thickness_mm: max_t,
            })
            .map_err(|e| e.to_string())?;
    }
    engine
        .execute(Command::UpdateConfig(cfg))
        .map_err(|e| e.to_string())?;

    if let Some(h) = params.height_mm {
        engine
            .execute(Command::SetTargetHeightMm(h))
            .map_err(|e| e.to_string())?;
    } else if let Some(s) = params.scale {
        engine
            .execute(Command::SetScale(s))
            .map_err(|e| e.to_string())?;
    } else {
        engine
            .execute(Command::UnfoldAll)
            .map_err(|e| e.to_string())?;
    }

    export_existing_document(engine.document(), output, params)
}

fn export_existing_document(
    doc: &foldcraft_core::Document,
    output: &Path,
    params: &ExportCliParams,
) -> Result<(), String> {
    let ext = output
        .extension()
        .and_then(|s| s.to_str())
        .map_or_default(str::to_ascii_lowercase);

    if ext == "foldcraft" {
        save_project_file(output, doc)
            .map_err(|e| format!("failed to write '{}': {e}", output.display()))?;
        println!("Saved FoldCraft project '{}' -> {}", doc.name, output.display());
        return Ok(());
    }

    let pattern = doc
        .pattern
        .as_ref()
        .ok_or_else(|| "unfold did not produce a pattern".to_string())?;
    let materials = doc.mesh.as_deref().map_or(&[][..], Mesh::materials);

    if ext == "pdf" {
        let summary = write_pdf_file_with_materials(
            output,
            pattern,
            materials,
            &doc.config,
            &doc.name,
            &params.pdf_opts,
        )
        .map_err(|e| format!("failed to write '{}': {e}", output.display()))?;
        println!(
            "Unfolded '{}' -> {} ({} page(s), {} faces, {} island(s), {} flap(s), {} bytes)",
            doc.name,
            output.display(),
            summary.page_count,
            pattern.total_face_count(),
            pattern.islands.len(),
            pattern.total_flap_count(),
            summary.byte_len
        );
    } else {
        write_svg_file_with_materials(output, pattern, materials, &doc.name, &params.svg_opts)
            .map_err(|e| format!("failed to write '{}': {e}", output.display()))?;
        println!(
            "Unfolded '{}' -> {} ({} faces, {} island(s), {} flap(s), sheet {:.1} x {:.1} mm)",
            doc.name,
            output.display(),
            pattern.total_face_count(),
            pattern.islands.len(),
            pattern.total_flap_count(),
            pattern.sheet_bbox.width(),
            pattern.sheet_bbox.height(),
        );
    }
    Ok(())
}

fn cmd_preview(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err(
            "usage: foldcraft preview <model.obj|stl|foldcraft|cube|textured-cube|tetrahedron|pyramid|icosahedron|l-prism> -o <preview.svg> [--width <px>] [--height <px>] [--show-names]"
                .to_string(),
        );
    }

    let target = args[0].as_str();
    let mut output = PathBuf::from("split_preview.svg");
    let mut width = 1280.0_f64;
    let mut height = 720.0_f64;
    let mut show_names = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "-o" | "--output" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| "missing path after -o/--output".to_string())?;
                output = PathBuf::from(val);
            }
            "--width" => {
                width = parse_f64_arg(args, i + 1, "--width")?;
                i += 1;
            }
            "--height" => {
                height = parse_f64_arg(args, i + 1, "--height")?;
                i += 1;
            }
            "--show-names" => {
                show_names = true;
            }
            flag => return Err(format!("unknown flag '{flag}'")),
        }
        i += 1;
    }

    let mut ctrl = AppController::default();
    ctrl.view_2d.show_component_names = show_names;
    match target {
        "cube" => ctrl.load_sample(SampleModel::Cube),
        "textured-cube" => ctrl.load_sample(SampleModel::TexturedCube),
        "tetrahedron" => ctrl.load_sample(SampleModel::Tetrahedron),
        "pyramid" => ctrl.load_sample(SampleModel::Pyramid),
        "icosahedron" => ctrl.load_sample(SampleModel::Icosahedron),
        "l-prism" => ctrl.load_sample(SampleModel::LPrism),
        file_path => {
            ctrl.open_mesh_file(Path::new(file_path))?;
            if ctrl.document().pattern.is_none() {
                ctrl.engine
                    .execute(Command::UnfoldAll)
                    .map_err(|e| e.to_string())?;
            }
        }
    }

    let svg = render_split_preview_svg(&mut ctrl, width.max(320.0), height.max(240.0));
    fs::write(&output, svg).map_err(|e| format!("failed to write '{}': {e}", output.display()))?;
    println!(
        "Rendered 3D+2D split preview for '{}' -> {} ({width:.0}x{height:.0}px)",
        ctrl.document().name,
        output.display()
    );
    Ok(())
}

fn file_stem_name(path: &Path) -> String {
    path.file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("Model")
        .to_string()
}

fn print_usage() {
    println!(
        "\
FoldCraft CLI v{} — 3D-to-2D Papercraft Unfolding Engine

USAGE:
    foldcraft inspect <model.step|stp|3mf|obj|stl|gltf|glb|foldcraft>
    foldcraft unfold <model.step|stp|3mf|obj|stl|gltf|glb|foldcraft> -o <pattern.svg|pdf|foldcraft> [OPTIONS]
    foldcraft sample <cube|textured-cube|tetrahedron|pyramid|icosahedron|l-prism> -o <out.svg|pdf|obj|stl|foldcraft> [OPTIONS]
    foldcraft preview <model.step|stp|3mf|obj|stl|gltf|glb|foldcraft|sample> -o <split_preview.svg> [--width <px>] [--height <px>] [--show-names]

OPTIONS:
    -o, --output <PATH>          Output file path (.svg, multi-page .pdf, or .foldcraft)
    --scale <FACTOR>             Uniform scale (mm per model unit)
    --height-mm <MM>             Scale model to exact target height in mm
    --size <MM>                  Base size for generated sample meshes (default: 50)
    --page-size <a4|a3|letter>   Target paper size for packing & PDF export
    --margin-mm <MM>             Printable page margin in mm (default: 12)
    --strategy <MODE>            Unfold strategy: compact, strips, rings-z, rings-y, rings-x
    --max-bend-deg <DEG>         Max allowed 2D bend (Knick) angle in strips (default: 25)
    --min-strip-width <MM>       Auto-merge parallel strips narrower than MM (0 = off, default: 8)
    --small-island-mm <MM>       Auto-attach small islands up to span MM (0 = off, default: 25)
    --small-island-cells <N>     Max cells (quads/tris) for small-island attach (0 = off, default: 12)
    --cad-auto                   Auto-classify thin CAD plates (<= 2.5 mm), rolled tubes & cardboard backings
    --cad-thin-mm <MM>           Auto-classify thin CAD plates up to thickness MM (plus tubes & backings)
    --paper-thickness-mm <MM>    Paper/cardstock thickness in mm (default: 0.25)
    --cutout-clearance-mm <MM>   Widen interior cutout holes/slots per side by MM (default: 0.0)
    --no-contact-flaps           Disable automatic 90° glue flaps on touching CAD box plates
    --allow-cardboard-flaps      Allow folding glue flaps directly on cardboard-backed parts
    --no-separate-backing        Pack cardboard-backed parts on the same sheets as paper parts
    --group-identical            Group identical parts into one cutout with xN badge
    --no-guides                  Omit dashed assembly footprints and 0 deg phase marks
    --flap-side <RULE>           Glue flap side rule: auto, top, bottom, per-seam
    --no-align                   Disable automatic horizontal alignment of unfolded strips
    --flap-width <MM>            Glue flap height in mm (default: 6)
    --min-flap-mm <MM>           Minimum edge length (mm) for automatic glue flaps (default: 1.8)
    --fold-threshold-deg <DEG>   Hide folds flatter than angle threshold in PDF (default: 5)
    --bleed-mm <MM>              Cut-edge texture bleed margin in mm (default: 0.0)
    --color-flaps                Tint glue flaps using neighboring face material color
    --no-textures                Disable baked UV textures in SVG/PDF output
    --no-flaps                   Disable glue flaps
    --no-edge-ids                Hide cut-edge pair IDs
    --show-cuts                  Draw outer non-flap cut lines in SVG/PDF
    --show-names                 Print CAD/Blender component names on islands in SVG/PDF/preview
    --show-flat                  Render coplanar flat interior seams in SVG
    --no-fill                    Omit face polygon fill
    --no-labels                  Omit island ID labels
    --no-reg-marks               Omit corner registration marks in PDF
    --no-header                  Omit header/footer & calibration bar in PDF
    -h, --help                   Print this help message
    -V, --version                Print version
",
        env!("CARGO_PKG_VERSION")
    );
}
