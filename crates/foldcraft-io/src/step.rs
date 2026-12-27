//! STEP (`.step` / `.stp`) CAD assembly importer via a local FreeCAD CLI (`freecadcmd`) bridge.
//!
//! Pure Rust cannot parse OpenCASCADE B-Rep/NURBS STEP files natively without a heavy C++
//! dependency. When FreeCAD is installed locally, FoldCraft invokes `freecadcmd` in headless
//! mode with an embedded Python script that:
//! 1. Imports the `.step`/`.stp` assembly (preserving component labels and exact millimeter scale).
//! 2. Tessellates each leaf `Part::Feature` solid with configurable linear deflection (preserving
//!    exact boolean-cut bores, slots, and thin plates).
//! 3. Emits a temporary `.3mf` assembly archive that FoldCraft reads via [`crate::load_3mf`].

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use foldcraft_core::Mesh;

use crate::IoError;
use crate::threemf::load_3mf;

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Default linear tessellation deflection (mm) passed to FreeCAD's `shape.tessellate(...)`.
pub const DEFAULT_STEP_DEFLECTION_MM: f64 = 0.25;

/// Options controlling the headless FreeCAD `.step` → `.3mf` conversion bridge.
#[derive(Debug, Clone, PartialEq)]
pub struct StepImportOptions {
    /// Explicit path to `freecadcmd` / `freecadcmd.exe`. When `None`, FoldCraft checks
    /// `FOLDCRAFT_FREECAD_CMD`, `PATH`, and standard Windows/macOS/Linux installation folders.
    pub freecad_cmd: Option<PathBuf>,
    /// Maximum chordal deviation in millimeters when tessellating curved B-Rep surfaces
    /// (clamped to `0.05..=2.0 mm`; default `0.25 mm`).
    pub linear_deflection_mm: f64,
}

impl Default for StepImportOptions {
    fn default() -> Self {
        Self {
            freecad_cmd: None,
            linear_deflection_mm: DEFAULT_STEP_DEFLECTION_MM,
        }
    }
}

/// Embedded FreeCAD Python bridge script executed headless by `freecadcmd`.
///
/// Parameters are passed via environment variables (`FOLDCRAFT_STEP_IN`, `FOLDCRAFT_3MF_OUT`,
/// `FOLDCRAFT_DEFLECTION_MM`) to avoid CLI flag parsing differences across FreeCAD 0.20–1.1.
pub const FREECAD_STEP_TO_3MF_SCRIPT: &str = r##"# -*- coding: utf-8 -*-
import os
import sys
import zipfile
from xml.sax.saxutils import escape as xml_escape

import FreeCAD as App
import Part

step_in = os.environ.get("FOLDCRAFT_STEP_IN", "").strip()
out_3mf = os.environ.get("FOLDCRAFT_3MF_OUT", "").strip()
deflection_raw = os.environ.get("FOLDCRAFT_DEFLECTION_MM", "0.25").strip()

if not step_in or not out_3mf:
    raise RuntimeError("Missing FOLDCRAFT_STEP_IN or FOLDCRAFT_3MF_OUT environment variable")

try:
    deflection = max(0.05, min(2.0, float(deflection_raw)))
except ValueError:
    deflection = 0.25

doc = App.newDocument("FoldCraftStepBridge")
loaded_via_import = False
try:
    import Import
    Import.insert(step_in, doc.Name)
    loaded_via_import = len(doc.Objects) > 0
except Exception:
    loaded_via_import = False

if not loaded_via_import:
    shape = Part.read(step_in)
    solids = shape.Solids if hasattr(shape, "Solids") and shape.Solids else [shape]
    base_name = os.path.splitext(os.path.basename(step_in))[0]
    for idx, solid in enumerate(solids, start=1):
        feat = doc.addObject("Part::Feature", f"Body_{idx}")
        feat.Label = base_name if len(solids) == 1 else f"{base_name}_{idx:02d}"
        feat.Shape = solid

doc.recompute()

objects_xml = []
build_xml = []
materials_xml = []
next_obj_id = 1
palette = [
    "#B8D8EB", "#E8EEF2", "#D1B88F", "#F0852E",
    "#3B424D", "#F7B81F", "#87B5C9", "#9FB3A4",
]

for obj in doc.Objects:
    if not obj.isDerivedFrom("Part::Feature"):
        continue
    shape = getattr(obj, "Shape", None)
    if shape is None or shape.isNull():
        continue
    verts, tris = shape.tessellate(deflection)
    if not verts or not tris:
        continue

    mat_idx = (next_obj_id - 1) % len(palette)
    color_hex = palette[mat_idx]
    vo = getattr(obj, "ViewObject", None)
    if vo is not None:
        try:
            sc = vo.ShapeColor
            r = max(0, min(255, int(round(sc[0] * 255))))
            g = max(0, min(255, int(round(sc[1] * 255))))
            b = max(0, min(255, int(round(sc[2] * 255))))
            color_hex = f"#{r:02X}{g:02X}{b:02X}"
        except Exception:
            pass

    label = (getattr(obj, "Label", None) or obj.Name or f"Part_{next_obj_id}").strip()
    label_xml = xml_escape(label, {'"': "&quot;"})
    mat_name_xml = xml_escape(f"Mat_{next_obj_id}", {'"': "&quot;"})
    pid = next_obj_id - 1
    materials_xml.append(f'      <base name="{mat_name_xml}" displaycolor="{color_hex}FF"/>')

    v_lines = [f'          <vertex x="{v.x:.5f}" y="{v.y:.5f}" z="{v.z:.5f}"/>' for v in verts]
    t_lines = [
        f'          <triangle v1="{t[0]}" v2="{t[1]}" v3="{t[2]}" pid="1" p1="{pid}"/>'
        for t in tris
        if t[0] != t[1] and t[1] != t[2] and t[2] != t[0]
    ]
    if not t_lines:
        continue

    objects_xml.append(
        f'    <object id="{next_obj_id + 1}" type="model" name="{label_xml}">\n'
        f'      <mesh>\n'
        f'        <vertices>\n' + "\n".join(v_lines) + "\n        </vertices>\n"
        f'        <triangles>\n' + "\n".join(t_lines) + "\n        </triangles>\n"
        f'      </mesh>\n'
        f'    </object>'
    )
    build_xml.append(f'    <item objectid="{next_obj_id + 1}"/>')
    next_obj_id += 1

if not objects_xml:
    raise RuntimeError(f"No tessellatable solid geometry found in STEP file: {step_in}")

content_types = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">\n'
    '  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>\n'
    '  <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>\n'
    '</Types>\n'
)
rels = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n'
    '  <Relationship Target="/3D/3dmodel.model" Id="rel0" '
    'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>\n'
    '</Relationships>\n'
)
model_xml = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<model unit="millimeter" xml:lang="en-US" '
    'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">\n'
    '  <resources>\n'
    '    <basematerials id="1">\n'
    + "\n".join(materials_xml) + "\n"
    '    </basematerials>\n'
    + "\n".join(objects_xml) + "\n"
    '  </resources>\n'
    '  <build>\n'
    + "\n".join(build_xml) + "\n"
    '  </build>\n'
    '</model>\n'
)

os.makedirs(os.path.dirname(os.path.abspath(out_3mf)), exist_ok=True)
with zipfile.ZipFile(out_3mf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    zf.writestr("[Content_Types].xml", content_types.encode("utf-8"))
    zf.writestr("_rels/.rels", rels.encode("utf-8"))
    zf.writestr("3D/3dmodel.model", model_xml.encode("utf-8"))

App.closeDocument(doc.Name)
sys.stdout.write(f"FOLDCRAFT_STEP_OK:{len(objects_xml)}\n")
sys.stdout.flush()
"##;

/// Returns the embedded FreeCAD Python bridge script source.
#[must_use]
pub const fn freecad_step_bridge_script() -> &'static str {
    FREECAD_STEP_TO_3MF_SCRIPT
}

/// Returns `true` when `path` has a `.step` or `.stp` extension (case-insensitive).
#[must_use]
pub fn is_step_extension(path: &Path) -> bool {
    path.extension()
        .and_then(|s| s.to_str())
        .is_some_and(|ext| matches!(ext.to_ascii_lowercase().as_str(), "step" | "stp"))
}

/// Returns the default cross-platform file path storing a user-selected `freecadcmd` path
/// (stored beside FoldCraft's `recent_files.txt`).
#[must_use]
pub fn default_freecad_cmd_store_path() -> Option<PathBuf> {
    if cfg!(target_os = "windows") {
        if let Some(appdata) = std::env::var_os("APPDATA") {
            return Some(PathBuf::from(appdata).join("FoldCraft").join("freecad_cmd.txt"));
        }
        return std::env::var_os("USERPROFILE")
            .map(|home| PathBuf::from(home).join(".foldcraft_freecad_cmd.txt"));
    }
    if cfg!(target_os = "macos") {
        return std::env::var_os("HOME").map(|home| {
            PathBuf::from(home)
                .join("Library")
                .join("Application Support")
                .join("FoldCraft")
                .join("freecad_cmd.txt")
        });
    }
    if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME")
        && !xdg.is_empty()
    {
        return Some(PathBuf::from(xdg).join("foldcraft").join("freecad_cmd.txt"));
    }
    std::env::var_os("HOME").map(|home| {
        PathBuf::from(home)
            .join(".config")
            .join("foldcraft")
            .join("freecad_cmd.txt")
    })
}

fn load_saved_freecad_cmd() -> Option<PathBuf> {
    let store = default_freecad_cmd_store_path()?;
    let raw = std::fs::read_to_string(store).ok()?;
    let first = raw.lines().map(str::trim).find(|l| !l.is_empty())?;
    resolve_freecad_cmd_path(Path::new(first))
}

/// Validates and persists a user-chosen FreeCAD path (`freecadcmd.exe`, `FreeCAD.exe`,
/// or a FreeCAD installation folder) so future GUI and CLI imports find it automatically.
pub fn save_freecad_cmd_path(candidate: &Path) -> Result<PathBuf, IoError> {
    let resolved = resolve_freecad_cmd_path(candidate).ok_or_else(|| IoError::Parse {
        format: "STEP",
        line: None,
        message: format!(
            "Unter '{}' wurde kein freecadcmd gefunden. Bitte 'freecadcmd.exe' (oder den FreeCAD-Ordner) auswählen.",
            candidate.display()
        ),
    })?;
    if let Some(store) = default_freecad_cmd_store_path() {
        if let Some(parent) = store.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(store, format!("{}\n", resolved.display()))?;
    }
    Ok(resolved)
}

/// Resolves a candidate path pointing to `freecadcmd`, `FreeCAD.exe`, or a FreeCAD install
/// folder to the actual `freecadcmd` executable when present.
#[must_use]
pub fn resolve_freecad_cmd_path(candidate: &Path) -> Option<PathBuf> {
    let exe_names: &[&str] = if cfg!(windows) {
        &["freecadcmd.exe", "FreeCADCmd.exe", "freecadcmd"]
    } else {
        &["freecadcmd", "FreeCADCmd"]
    };

    if candidate.is_file() {
        let lower_name = candidate
            .file_name()
            .and_then(|s| s.to_str())
            .map_or_default(str::to_ascii_lowercase);
        if lower_name.contains("freecadcmd") || lower_name == "freecad.cmd" {
            return Some(candidate.to_path_buf());
        }
        // If the user selected `FreeCAD.exe` (GUI binary), resolve the CLI binary right next to it.
        if let Some(parent) = candidate.parent() {
            for name in exe_names {
                let sibling = parent.join(name);
                if sibling.is_file() {
                    return Some(sibling);
                }
            }
            let in_bin = parent.join("bin");
            for name in exe_names {
                let nested = in_bin.join(name);
                if nested.is_file() {
                    return Some(nested);
                }
            }
        }
        return None;
    }

    if candidate.is_dir() {
        for sub in ["", "bin", "Contents/Resources/bin", "Contents/MacOS"] {
            let base = if sub.is_empty() {
                candidate.to_path_buf()
            } else {
                candidate.join(sub)
            };
            for name in exe_names {
                let p = base.join(name);
                if p.is_file() {
                    return Some(p);
                }
            }
        }
    }

    None
}

/// Attempts to locate a local `freecadcmd` executable without spawning any process.
///
/// Search order:
/// 1. `FOLDCRAFT_FREECAD_CMD` environment variable
/// 2. Saved path in FoldCraft's config file (`freecad_cmd.txt`)
/// 3. `PATH` lookup (`freecadcmd`, `FreeCADCmd`, `freecadcmd.exe`, `FreeCADCmd.exe`)
/// 4. Dynamic scan of standard Windows, macOS, and Linux installation folders (`FreeCAD*`)
#[must_use]
pub fn detect_freecad_cmd() -> Option<PathBuf> {
    if let Some(env_path) = std::env::var_os("FOLDCRAFT_FREECAD_CMD")
        && let Some(resolved) = resolve_freecad_cmd_path(Path::new(&env_path))
    {
        return Some(resolved);
    }

    if let Some(saved) = load_saved_freecad_cmd() {
        return Some(saved);
    }

    let names: &[&str] = if cfg!(windows) {
        &["freecadcmd.exe", "FreeCADCmd.exe", "freecadcmd"]
    } else {
        &["freecadcmd", "FreeCADCmd"]
    };

    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            for name in names {
                let candidate = dir.join(name);
                if candidate.is_file() {
                    return Some(candidate);
                }
            }
        }
    }

    standard_freecad_candidates()
        .into_iter()
        .find_map(|candidate| resolve_freecad_cmd_path(&candidate))
}

fn push_freecad_subdirs(out: &mut Vec<PathBuf>, parent: &Path) {
    let Ok(entries) = std::fs::read_dir(parent) else {
        return;
    };
    let mut dirs: Vec<PathBuf> = entries
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| {
            p.is_dir()
                && p.file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(|n| n.to_ascii_lowercase().starts_with("freecad"))
        })
        .collect();
    // Sort descending so newer versions (e.g. FreeCAD 1.1 before 1.0 before 0.21) win.
    dirs.sort_by(|a, b| b.cmp(a));
    out.extend(dirs);
}

fn standard_freecad_candidates() -> Vec<PathBuf> {
    let mut out = Vec::new();

    if cfg!(windows) {
        for env_key in ["ProgramFiles", "ProgramW6432", "ProgramFiles(x86)"] {
            if let Some(base) = std::env::var_os(env_key) {
                push_freecad_subdirs(&mut out, Path::new(&base));
            }
        }
        if let Some(local) = std::env::var_os("LOCALAPPDATA") {
            let local_dir = PathBuf::from(local);
            push_freecad_subdirs(&mut out, &local_dir.join("Programs"));
            push_freecad_subdirs(&mut out, &local_dir.join("Microsoft").join("WinGet").join("Packages"));
        }
        if let Some(home) = std::env::var_os("USERPROFILE") {
            let home_dir = PathBuf::from(home);
            out.push(home_dir.join("scoop").join("apps").join("freecad").join("current"));
            push_freecad_subdirs(&mut out, &home_dir.join("scoop").join("apps"));
        }
        for root in ["C:\\", "D:\\", "C:\\Tools", "D:\\Tools", "C:\\Programme", "D:\\Programme"] {
            push_freecad_subdirs(&mut out, Path::new(root));
        }
    } else if cfg!(target_os = "macos") {
        push_freecad_subdirs(&mut out, Path::new("/Applications"));
        out.push(PathBuf::from("/opt/homebrew/bin/freecadcmd"));
    } else {
        out.push(PathBuf::from("/usr/bin/freecadcmd"));
        out.push(PathBuf::from("/usr/local/bin/freecadcmd"));
        out.push(PathBuf::from("/snap/bin/freecad.cmd"));
        push_freecad_subdirs(&mut out, Path::new("/opt"));
    }

    out
}

struct TempFileGuard(PathBuf);

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Loads a `.step`/`.stp` file using default [`StepImportOptions`].
pub fn load_step(path: &Path) -> Result<Mesh, IoError> {
    load_step_with_options(path, &StepImportOptions::default())
}

/// Loads a `.step`/`.stp` file by invoking a local `freecadcmd` bridge to produce a
/// millimeter-accurate multi-component `.3mf` mesh and importing it with [`load_3mf`].
pub fn load_step_with_options(path: &Path, options: &StepImportOptions) -> Result<Mesh, IoError> {
    if !path.is_file() {
        return Err(IoError::Io(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("STEP-Datei nicht gefunden: {}", path.display()),
        )));
    }

    let freecad_bin = options
        .freecad_cmd
        .as_deref()
        .and_then(resolve_freecad_cmd_path)
        .or_else(detect_freecad_cmd)
        .ok_or_else(|| IoError::Parse {
            format: "STEP",
            line: None,
            message: "FreeCAD-CLI (freecadcmd) wurde nicht gefunden. Bitte FreeCAD installieren, \
                 die Umgebungsvariable FOLDCRAFT_FREECAD_CMD setzen oder das Modell in FreeCAD \
                 als .3mf exportieren."
                .to_string(),
        })?;

    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let temp_dir = std::env::temp_dir();

    let script_path = temp_dir.join(format!("foldcraft_step_bridge_{pid}_{stamp}_{seq}.py"));
    let out_3mf_path = temp_dir.join(format!("foldcraft_step_out_{pid}_{stamp}_{seq}.3mf"));
    let _script_guard = TempFileGuard(script_path.clone());
    let _out_guard = TempFileGuard(out_3mf_path.clone());

    std::fs::write(&script_path, FREECAD_STEP_TO_3MF_SCRIPT)?;

    let deflection = options.linear_deflection_mm.clamp(0.05, 2.0);
    let output = Command::new(&freecad_bin)
        .arg(&script_path)
        .env("FOLDCRAFT_STEP_IN", path)
        .env("FOLDCRAFT_3MF_OUT", &out_3mf_path)
        .env("FOLDCRAFT_DEFLECTION_MM", format!("{deflection:.4}"))
        .output()
        .map_err(|err| IoError::Parse {
            format: "STEP",
            line: None,
            message: format!(
                "Konnte FreeCAD-CLI ({}) nicht starten: {err}",
                freecad_bin.display()
            ),
        })?;

    if !output.status.success() || !out_3mf_path.is_file() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        let detail = if stderr.trim().is_empty() {
            stdout.trim().to_string()
        } else {
            stderr.trim().to_string()
        };
        return Err(IoError::Parse {
            format: "STEP",
            line: None,
            message: format!(
                "FreeCAD-STEP-Konvertierung fehlgeschlagen ({}): {detail}",
                output.status
            ),
        });
    }

    load_3mf(&out_3mf_path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recognizes_step_extensions_case_insensitively() {
        assert!(is_step_extension(Path::new("model.step")));
        assert!(is_step_extension(Path::new("MODEL.STP")));
        assert!(!is_step_extension(Path::new("model.3mf")));
        assert!(!is_step_extension(Path::new("model.obj")));
    }

    #[test]
    fn bridge_script_contains_required_3mf_markers() {
        let s = freecad_step_bridge_script();
        assert!(s.contains("FOLDCRAFT_STEP_IN"));
        assert!(s.contains("FOLDCRAFT_3MF_OUT"));
        assert!(s.contains("unit=\"millimeter\""));
        assert!(s.contains("3D/3dmodel.model"));
        assert!(s.contains("shape.tessellate(deflection)"));
    }

    #[test]
    fn bridge_script_compiles_with_python3_when_available() {
        let Ok(python) = Command::new("python3").arg("--version").output() else {
            return;
        };
        if !python.status.success() {
            return;
        }
        let temp_py = std::env::temp_dir().join(format!(
            "foldcraft_test_step_bridge_{}.py",
            std::process::id()
        ));
        let _guard = TempFileGuard(temp_py.clone());
        std::fs::write(&temp_py, freecad_step_bridge_script()).expect("write temp py");
        let status = Command::new("python3")
            .args(["-m", "py_compile"])
            .arg(&temp_py)
            .status()
            .expect("run python3 py_compile");
        assert!(status.success(), "embedded FreeCAD bridge script must be valid Python");
        // Clean up __pycache__ emitted by py_compile inside temp dir if any.
        let _ = std::fs::remove_dir_all(std::env::temp_dir().join("__pycache__"));
    }

    #[test]
    fn load_step_reports_clear_error_for_missing_file() {
        let err = load_step(Path::new("/nonexistent/foldcraft_missing_model.step")).unwrap_err();
        assert!(err.to_string().contains("STEP-Datei nicht gefunden"));
    }

    #[test]
    fn load_step_supports_mock_freecad_cli_bridge() {
        if cfg!(windows) {
            return;
        }
        let dir = std::env::temp_dir().join(format!("foldcraft_mock_fc_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let step_file = dir.join("dummy.step");
        std::fs::write(&step_file, "ISO-10303-21;\nEND-ISO-10303-21;\n").expect("write dummy step");
        let mock_bin = dir.join("mock_freecadcmd.sh");
        let script = r#"#!/usr/bin/env bash
set -euo pipefail
python3 - <<'PY'
import os, zipfile
out = os.environ["FOLDCRAFT_3MF_OUT"]
ct = '<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/></Types>'
rels = '<?xml version="1.0"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/></Relationships>'
model = '<?xml version="1.0"?><model unit="millimeter" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02"><resources><object id="1" type="model" name="TestPlate"><mesh><vertices><vertex x="0" y="0" z="0"/><vertex x="10" y="0" z="0"/><vertex x="0" y="10" z="0"/><vertex x="0" y="0" z="10"/></vertices><triangles><triangle v1="0" v2="2" v3="1"/><triangle v1="0" v2="1" v3="3"/><triangle v1="1" v2="2" v3="3"/><triangle v1="2" v2="0" v3="3"/></triangles></mesh></object></resources><build><item objectid="1"/></build></model>'
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    z.writestr("[Content_Types].xml", ct)
    z.writestr("_rels/.rels", rels)
    z.writestr("3D/3dmodel.model", model)
PY
"#;
        std::fs::write(&mock_bin, script).expect("write mock bin");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mut perms = std::fs::metadata(&mock_bin).expect("meta").permissions();
            perms.set_mode(0o755);
            std::fs::set_permissions(&mock_bin, perms).expect("chmod");
        }

        let mesh = load_step_with_options(
            &step_file,
            &StepImportOptions {
                freecad_cmd: Some(mock_bin),
                linear_deflection_mm: 0.25,
            },
        )
        .expect("mock step import");
        assert_eq!(mesh.faces().len(), 4);
        assert_eq!(mesh.components(), &["TestPlate".to_string()]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn resolves_freecad_cmd_from_exe_sibling_and_directory() {
        let dir = std::env::temp_dir().join(format!("foldcraft_resolve_fc_{}", std::process::id()));
        let bin_dir = dir.join("FreeCAD 1.0.2").join("bin");
        let _ = std::fs::create_dir_all(&bin_dir);
        let cmd_name = if cfg!(windows) {
            "freecadcmd.exe"
        } else {
            "freecadcmd"
        };
        let gui_name = if cfg!(windows) {
            "FreeCAD.exe"
        } else {
            "freecad"
        };
        let cmd_path = bin_dir.join(cmd_name);
        let gui_path = bin_dir.join(gui_name);
        std::fs::write(&cmd_path, "").expect("write cmd");
        std::fs::write(&gui_path, "").expect("write gui");

        assert_eq!(resolve_freecad_cmd_path(&cmd_path), Some(cmd_path.clone()));
        assert_eq!(
            resolve_freecad_cmd_path(&gui_path),
            Some(cmd_path.clone()),
            "selecting GUI binary must resolve sibling freecadcmd"
        );
        assert_eq!(
            resolve_freecad_cmd_path(&dir.join("FreeCAD 1.0.2")),
            Some(cmd_path),
            "selecting install root must resolve bin/freecadcmd"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
