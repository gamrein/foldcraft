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

/// Default linear tessellation deflection (mm) passed to FreeCAD's mesher.
pub const DEFAULT_STEP_DEFLECTION_MM: f64 = 0.35;

/// Default angular tessellation deflection (radians, ~22° ≈ 16 segments per circle)
/// preventing OpenCASCADE from producing 120+ tiny sliver faces around curved bores & cams.
pub const DEFAULT_STEP_ANGULAR_DEFLECTION_RAD: f64 = 0.38;

/// Options controlling the headless FreeCAD `.step` → `.3mf` conversion bridge.
#[derive(Debug, Clone, PartialEq)]
pub struct StepImportOptions {
    /// Explicit path to `freecadcmd` / `freecadcmd.exe`. When `None`, FoldCraft checks
    /// `FOLDCRAFT_FREECAD_CMD`, `PATH`, and standard Windows/macOS/Linux installation folders.
    pub freecad_cmd: Option<PathBuf>,
    /// Maximum chordal deviation in millimeters when tessellating curved B-Rep surfaces
    /// (clamped to `0.05..=2.0 mm`; default `0.35 mm`).
    pub linear_deflection_mm: f64,
    /// Maximum angular deviation in radians for curved B-Rep faces
    /// (clamped to `0.15..=0.80 rad`; default `0.38 rad` ≈ 16 segments per full circle).
    pub angular_deflection_rad: f64,
}

impl Default for StepImportOptions {
    fn default() -> Self {
        Self {
            freecad_cmd: None,
            linear_deflection_mm: DEFAULT_STEP_DEFLECTION_MM,
            angular_deflection_rad: DEFAULT_STEP_ANGULAR_DEFLECTION_RAD,
        }
    }
}

/// Embedded FreeCAD Python bridge script executed headless by `freecadcmd`.
///
/// Parameters are passed via environment variables (`FOLDCRAFT_STEP_IN`, `FOLDCRAFT_3MF_OUT`,
/// `FOLDCRAFT_DEFLECTION_MM`, `FOLDCRAFT_ANGULAR_DEFLECTION_RAD`) to avoid CLI flag parsing
/// differences across FreeCAD 0.20–1.1.
pub const FREECAD_STEP_TO_3MF_SCRIPT: &str = r##"# -*- coding: utf-8 -*-
import os
import sys
import zipfile
from xml.sax.saxutils import escape as xml_escape

import FreeCAD as App
import Part

step_in = os.environ.get("FOLDCRAFT_STEP_IN", "").strip()
out_3mf = os.environ.get("FOLDCRAFT_3MF_OUT", "").strip()
deflection_raw = os.environ.get("FOLDCRAFT_DEFLECTION_MM", "0.35").strip()
angular_raw = os.environ.get("FOLDCRAFT_ANGULAR_DEFLECTION_RAD", "0.38").strip()

if not step_in or not out_3mf:
    raise RuntimeError("Missing FOLDCRAFT_STEP_IN or FOLDCRAFT_3MF_OUT environment variable")

try:
    deflection = max(0.05, min(2.0, float(deflection_raw)))
except ValueError:
    deflection = 0.35

try:
    angular_deflection = max(0.15, min(0.80, float(angular_raw)))
except ValueError:
    angular_deflection = 0.38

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

def extract_step_colors_by_name(step_path):
    """Extracts per-solid/product RGB colors from AP214/AP242 STEP files in headless mode."""
    import re
    try:
        with open(step_path, "r", encoding="utf-8", errors="ignore") as fh:
            text = fh.read()
    except Exception:
        return {}

    entities = {}
    for m in re.finditer(r"#(\d+)\s*=\s*([A-Z0-9_]+)\s*\(([^;]*)\)\s*;", text, re.DOTALL):
        entities[m.group(1)] = (m.group(2), m.group(3))

    def refs_in(args):
        return re.findall(r"#(\d+)", args)

    def first_str(args):
        sm = re.search(r"'((?:[^']|'')*)'", args)
        return sm.group(1).replace("''", "'").strip() if sm else ""

    rgb_by_id = {}
    for eid, (etype, args) in entities.items():
        if etype == "COLOUR_RGB":
            nums = re.findall(r"[-+]?\d*\.?\d+(?:[Ee][-+]?\d+)?", args)
            if len(nums) >= 3:
                try:
                    r = max(0, min(255, int(round(float(nums[-3]) * 255.0))))
                    g = max(0, min(255, int(round(float(nums[-2]) * 255.0))))
                    b = max(0, min(255, int(round(float(nums[-1]) * 255.0))))
                    rgb_by_id[eid] = f"#{r:02X}{g:02X}{b:02X}"
                except ValueError:
                    pass

    if not rgb_by_id:
        return {}

    # Propagate colour IDs through AP214/AP242 style wrapper chain to STYLED_ITEM targets.
    color_of = dict(rgb_by_id)
    chain_types = {
        "FILL_AREA_STYLE_COLOUR",
        "FILL_AREA_STYLE",
        "SURFACE_STYLE_FILL_AREA",
        "SURFACE_SIDE_STYLE",
        "SURFACE_STYLE_USAGE",
        "PRESENTATION_STYLE_ASSIGNMENT",
        "DRAUGHTING_PRE_DEFINED_COLOUR",
    }
    for _ in range(8):
        changed = False
        for eid, (etype, args) in entities.items():
            if eid in color_of or etype not in chain_types:
                continue
            for ref in refs_in(args):
                if ref in color_of:
                    color_of[eid] = color_of[ref]
                    changed = True
                    break
        if not changed:
            break

    # Map every named geometry / shape representation entity to its hex color.
    by_name = {}
    by_entity_id = {}
    for eid, (etype, args) in entities.items():
        if etype not in ("STYLED_ITEM", "OVER_RIDING_STYLED_ITEM"):
            continue
        refs = refs_in(args)
        if len(refs) < 2:
            continue
        hex_col = None
        for r in refs[:-1]:
            if r in color_of:
                hex_col = color_of[r]
                break
        if not hex_col:
            continue
        target_id = refs[-1]
        by_entity_id[target_id] = hex_col
        t_ent = entities.get(target_id)
        if t_ent:
            t_name = first_str(t_ent[1])
            if t_name:
                by_name[t_name] = hex_col
                by_name[t_name.lower()] = hex_col

    # Also bridge SHAPE_DEFINITION_REPRESENTATION -> PRODUCT name -> MANIFOLD_SOLID_BREP color.
    for eid, (etype, args) in entities.items():
        if etype != "SHAPE_DEFINITION_REPRESENTATION":
            continue
        refs = refs_in(args)
        if len(refs) < 2:
            continue
        pds_id, rep_id = refs[0], refs[1]
        rep = entities.get(rep_id)
        if not rep:
            continue
        rep_refs = refs_in(rep[1])
        rep_col = by_entity_id.get(rep_id)
        if not rep_col:
            for rr in rep_refs:
                if rr in by_entity_id:
                    rep_col = by_entity_id[rr]
                    break
        if not rep_col:
            continue
        # Walk PDS -> PDF -> PD -> PRODUCT for label
        cur_ids = [pds_id]
        seen = set()
        while cur_ids:
            cid = cur_ids.pop()
            if cid in seen:
                continue
            seen.add(cid)
            ent = entities.get(cid)
            if not ent:
                continue
            if ent[0] == "PRODUCT":
                pname = first_str(ent[1])
                if pname:
                    by_name[pname] = rep_col
                    by_name[pname.lower()] = rep_col
            elif ent[0] in (
                "PRODUCT_DEFINITION_SHAPE",
                "PRODUCT_DEFINITION",
                "PRODUCT_DEFINITION_FORMATION",
                "PRODUCT_DEFINITION_FORMATION_WITH_SPECIFIED_SOURCE",
            ):
                cur_ids.extend(refs_in(ent[1]))

    return by_name

step_colors = extract_step_colors_by_name(step_in)

objects_xml = []
build_xml = []
materials_xml = []
next_obj_id = 1
palette = [
    "#B8D8EB", "#E8EEF2", "#D1B88F", "#F0852E",
    "#3B424D", "#F7B81F", "#87B5C9", "#9FB3A4",
]

def tessellate_for_papercraft(shape, lin_deflection, ang_deflection):
    """Uses MeshPart with explicit angular deflection so circles become ~16 clean segments
    instead of 120+ tiny sliver faces (preserving glue flaps on cams & washers)."""
    try:
        import MeshPart

        m = MeshPart.meshFromShape(
            Shape=shape,
            LinearDeflection=lin_deflection,
            AngularDeflection=ang_deflection,
            Relative=False,
        )
        verts, tris = m.Topology
        if verts and tris:
            return verts, tris
    except Exception:
        pass
    return shape.tessellate(lin_deflection)

for obj in doc.Objects:
    if not obj.isDerivedFrom("Part::Feature"):
        continue
    shape = getattr(obj, "Shape", None)
    if shape is None or shape.isNull():
        continue
    verts, tris = tessellate_for_papercraft(shape, deflection, angular_deflection)
    if not verts or not tris:
        continue

    label = (getattr(obj, "Label", None) or obj.Name or f"Part_{next_obj_id}").strip()
    mat_idx = (next_obj_id - 1) % len(palette)
    color_hex = (
        step_colors.get(label)
        or step_colors.get(label.lower())
        or step_colors.get(obj.Name)
        or step_colors.get(obj.Name.lower())
        or palette[mat_idx]
    )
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
    let angular = options.angular_deflection_rad.clamp(0.15, 0.80);
    let output = Command::new(&freecad_bin)
        .arg(&script_path)
        .env("FOLDCRAFT_STEP_IN", path)
        .env("FOLDCRAFT_3MF_OUT", &out_3mf_path)
        .env("FOLDCRAFT_DEFLECTION_MM", format!("{deflection:.4}"))
        .env("FOLDCRAFT_ANGULAR_DEFLECTION_RAD", format!("{angular:.4}"))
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
        assert!(s.contains("MeshPart.meshFromShape"));
        assert!(s.contains("FOLDCRAFT_ANGULAR_DEFLECTION_RAD"));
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
                ..Default::default()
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

    #[test]
    fn bridge_script_extracts_step_rgb_colors_headlessly() {
        let Ok(python) = Command::new("python3").arg("--version").output() else {
            return;
        };
        if !python.status.success() {
            return;
        }
        let script = freecad_step_bridge_script();
        let start = script
            .find("def extract_step_colors_by_name")
            .expect("extract fn start");
        let end = script
            .find("step_colors = extract_step_colors_by_name")
            .expect("extract fn end");
        let fn_src = &script[start..end];

        let dir = std::env::temp_dir().join(format!("foldcraft_step_col_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let step_path = dir.join("penguin.step");
        let step_sample = "\
#10 = PRODUCT('08_Pinguin_Koerper','08_Pinguin_Koerper','',(#11));
#12 = PRODUCT_DEFINITION_FORMATION('',$,#10);
#13 = PRODUCT_DEFINITION('design','',#12,#14);
#15 = PRODUCT_DEFINITION_SHAPE('',$,#13);
#16 = MANIFOLD_SOLID_BREP('Pinguin_Body',#17);
#18 = ADVANCED_BREP_SHAPE_REPRESENTATION('',(#16),#19);
#20 = SHAPE_DEFINITION_REPRESENTATION(#15,#18);
#21 = COLOUR_RGB('',0.15,0.17,0.21);
#22 = FILL_AREA_STYLE_COLOUR('',#21);
#23 = FILL_AREA_STYLE('',(#22));
#24 = SURFACE_STYLE_FILL_AREA(#23);
#25 = SURFACE_SIDE_STYLE('',(#24));
#26 = SURFACE_STYLE_USAGE(.BOTH.,#25);
#27 = PRESENTATION_STYLE_ASSIGNMENT((#26));
#28 = STYLED_ITEM('color',(#27),#16);
";
        std::fs::write(&step_path, step_sample).expect("write step sample");

        let runner = format!(
            "{fn_src}\ncols = extract_step_colors_by_name(r'{}')\nassert cols.get('08_Pinguin_Koerper') == '#262B36', cols\nassert cols.get('Pinguin_Body') == '#262B36', cols\n",
            step_path.display()
        );
        let status = Command::new("python3")
            .args(["-c", &runner])
            .status()
            .expect("run python3 color parser test");
        let _ = std::fs::remove_dir_all(&dir);
        assert!(status.success(), "AP214 STEP RGB parser must resolve #262B36");
    }
}
