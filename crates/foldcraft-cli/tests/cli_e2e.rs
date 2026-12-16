use std::fs;
use std::process::Command;

#[test]
fn cli_end_to_end_sample_inspect_and_unfold_obj_and_stl() {
    let bin = env!("CARGO_BIN_EXE_foldcraft");
    let temp_dir = std::env::temp_dir().join(format!(
        "foldcraft_cli_e2e_{}",
        std::process::id()
    ));
    fs::create_dir_all(&temp_dir).expect("create temp dir");

    let obj_path = temp_dir.join("icosahedron.obj");
    let stl_path = temp_dir.join("l_prism.stl");
    let obj_svg = temp_dir.join("icosahedron.svg");
    let stl_svg = temp_dir.join("l_prism.svg");

    // 1. Export sample OBJ
    let status = Command::new(bin)
        .args(["sample", "icosahedron", "--size", "80", "-o"])
        .arg(&obj_path)
        .status()
        .expect("run sample obj");
    assert!(status.success());

    // 2. Inspect OBJ
    let out = Command::new(bin)
        .arg("inspect")
        .arg(&obj_path)
        .output()
        .expect("run inspect");
    assert!(out.status.success());
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("Triangles:     20"), "got:\n{stdout}");

    // 3. Unfold OBJ to millimeter SVG with exact height
    let status = Command::new(bin)
        .arg("unfold")
        .arg(&obj_path)
        .args(["--height-mm", "100", "-o"])
        .arg(&obj_svg)
        .status()
        .expect("run unfold obj");
    assert!(status.success());
    let svg_text = fs::read_to_string(&obj_svg).expect("read svg");
    assert!(svg_text.contains(r#"id="cut-lines""#));
    assert!(svg_text.contains(r#"id="mountain-folds""#));

    // 4. Export binary STL of non-convex L-prism and unfold it
    let status = Command::new(bin)
        .args(["sample", "l-prism", "--size", "60", "-o"])
        .arg(&stl_path)
        .status()
        .expect("run sample stl");
    assert!(status.success());

    let status = Command::new(bin)
        .arg("unfold")
        .arg(&stl_path)
        .arg("-o")
        .arg(&stl_svg)
        .status()
        .expect("run unfold stl");
    assert!(status.success());
    let l_svg_text = fs::read_to_string(&stl_svg).expect("read l_prism svg");
    assert!(l_svg_text.contains(r#"id="valley-folds""#));

    // 5. Unfold OBJ directly to scale-accurate vector PDF
    let obj_pdf = temp_dir.join("icosahedron.pdf");
    let status = Command::new(bin)
        .arg("unfold")
        .arg(&obj_path)
        .args(["--height-mm", "120", "--page-size", "a4", "-o"])
        .arg(&obj_pdf)
        .status()
        .expect("run unfold pdf");
    assert!(status.success());
    let pdf_bytes = fs::read(&obj_pdf).expect("read pdf");
    assert!(pdf_bytes.starts_with(b"%PDF-1.4\n"));
    let pdf_str = String::from_utf8_lossy(&pdf_bytes);
    assert!(pdf_str.contains("50 mm Test:"));
    assert!(pdf_str.ends_with("%%EOF\n"));

    let _ = fs::remove_dir_all(&temp_dir);
}

#[test]
fn cli_end_to_end_textured_obj_mtl_project_and_pdf_export() {
    let bin = env!("CARGO_BIN_EXE_foldcraft");
    let temp_dir = std::env::temp_dir().join(format!(
        "foldcraft_cli_e2e_tex_{}",
        std::process::id()
    ));
    fs::create_dir_all(&temp_dir).expect("create temp dir");

    let tex_obj = temp_dir.join("dice.obj");
    let tex_proj = temp_dir.join("dice.foldcraft");
    let tex_svg = temp_dir.join("dice.svg");
    let tex_pdf = temp_dir.join("dice.pdf");

    let status = Command::new(bin)
        .args(["sample", "textured-cube", "--size", "45", "-o"])
        .arg(&tex_obj)
        .status()
        .expect("run sample textured-cube obj");
    assert!(status.success());
    assert!(temp_dir.join("dice.mtl").exists());

    let status = Command::new(bin)
        .arg("unfold")
        .arg(&tex_obj)
        .args(["--bleed-mm", "2.0", "--color-flaps", "-o"])
        .arg(&tex_proj)
        .status()
        .expect("unfold textured obj to .foldcraft");
    assert!(status.success());

    let status = Command::new(bin)
        .arg("unfold")
        .arg(&tex_proj)
        .args(["--bleed-mm", "1.5", "--color-flaps", "-o"])
        .arg(&tex_svg)
        .status()
        .expect("unfold .foldcraft to textured svg");
    assert!(status.success());
    let tex_svg_str = fs::read_to_string(&tex_svg).expect("read textured svg");
    assert!(tex_svg_str.contains("data:image/png;base64,"));

    let status = Command::new(bin)
        .arg("unfold")
        .arg(&tex_proj)
        .args(["--bleed-mm", "1.5", "--color-flaps", "-o"])
        .arg(&tex_pdf)
        .status()
        .expect("unfold .foldcraft to textured pdf");
    assert!(status.success());
    let tex_pdf_bytes = fs::read(&tex_pdf).expect("read textured pdf");
    let tex_pdf_str = String::from_utf8_lossy(&tex_pdf_bytes);
    assert!(tex_pdf_str.contains("/Subtype /Image"));
    assert!(tex_pdf_str.contains("/SMask"));
    assert!(tex_pdf_str.ends_with("%%EOF\n"));

    let _ = fs::remove_dir_all(&temp_dir);
}
