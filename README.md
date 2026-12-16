# FoldCraft

Open-source, cross-platform 3D-to-2D papercraft unfolding software written in pure Rust (inspired by the engine-first architecture of the ArtCraft suite).

## Workspace Architecture

| Crate | Role |
|---|---|
| `crates/foldcraft-math` | 2D/3D vector math, signed dihedral angles, isometric triangle unfolding, 2D SAT overlap detection |
| `crates/foldcraft-core` | Pure-data `Document`, manifold `Mesh` topology with materials & UVs, priority spanning-tree unfolder, collision-checked & tinted glue flaps, cut-pair IDs, multi-page shelf packer, `CommandEngine` with Undo/Redo & `COMMAND_REGISTRY` |
| `crates/foldcraft-io` | Wavefront `.obj` + `.mtl` (UV & material) & ASCII/Binary `.stl` importers, pure-Rust PNG/BMP/PPM image codec & Base64, 2D UV texture baking with cut-edge bleed dilation, millimeter-accurate `.svg` exporter, pure-Rust multi-page 1:1 `.pdf` exporter (vectors + `/SMask` alpha-transparent textures), and self-contained `.foldcraft` project save/load |
| `crates/foldcraft-viewport` | GUI-agnostic 3D orbit camera, 2D sheet camera, hardware-UV textured triangle emission, 3D↔2D picking & bidirectional hover/selection sync, `ToolMode`, `PaperPreset` (A4/A3/Letter/Custom), `UiTheme` (Dark/Light), `AppController`, headless Split-View SVG renderer |
| `crates/foldcraft-cli` | Headless CLI driving `CommandEngine` & `foldcraft-viewport` (`inspect`, `unfold`, `sample`, `preview`) supporting `.obj`/`.mtl`, `.stl`, `.foldcraft`, `.svg`, and multi-page `.pdf` |
| `crates/foldcraft-app` | Native cross-platform desktop GUI (`eframe` 0.37 / `egui` + `wgpu`, `rfd` native file dialogs) with GPU-textured 3D/2D viewports, Dark/Light theme, and keyboard shortcut help for Windows, macOS, and Linux |

## Interactive Desktop Features

- **Split-View Workspace**: Hardware-accelerated textured 3D viewport (left) + millimeter-scale textured 2D pattern sheet (right) with Inspector panel, Dark/Light theme switcher, keyboard shortcuts dialog (`Hilfe → Tastenkürzel & Bedienung…`), and clickable Undo/Redo history.
- **4 Tool Modes (`1`–`4`)**:
  - `1` **Kamera (Navigate)**: 3D orbit/pan/zoom & 2D pan/zoom (`Escape` returns here).
  - `2` **Schneiden/Fügen (Cut/Join)**: Click any edge in 3D or 2D to cut or re-join seams with instant re-unfolding & Undo/Redo.
  - `3` **Insel bewegen (Move/Rotate)**: Drag 2D islands smoothly (`Shift`/right-drag or `Q`/`E` to rotate), with live overlap & margin warnings.
  - `4` **Klebelaschen (Edit Flaps)**: Click cut seams to cycle glue flaps (`Auto → Seite A → Seite B → Aus`), configurable width/angle/style (`Trapez` / `Breit` / `Keine`), optional color-tinted flaps (`Klebelaschen einfärben`), and automatic matching pair numbers (`1`, `2`, …).
- **Productive Strip Unfolding & One-Sided Glue Flaps**:
  - Switchable unfolding strategies: `Standard (Kompakt)`, `Streifen (Linear)` (non-branching strips capped to page size), and axis rings (`Ringe Z / Y / X`), configurable **max strip bend angle (`Max. Knick`, default `25°` / `--max-bend-deg`)** to prevent kinks in both quad and triangle strips, plus automatic minimum-area horizontal alignment (`Auto-Ausrichten`) and a one-click **`⚡ Streifen + Einseitige Laschen`** preset.
  - One-sided glue flap rules (`Standard (Auto)`, `Einseitig (Oben)`, `Einseitig (Unten)`, `Einseitig pro Naht`) that keep entire seams consistently on one side without zig-zagging, plus sequential contour pair numbering (`1, 2, 3, 4 …` along each strip).
  - Fast batch editing with full Undo/Redo: **`Shift+Click` in Cut/Join (2)** cuts/joins an entire 3D edge loop; **`Shift+Click` in Edit Flaps (4)** flips an entire contiguous seam chain; and one-click island buttons (`Alle an`, `Alle aus`, `Umkehren`, `Nur Oben/Unten/Links/Rechts`).
- **Materials, UV Textures & Cut-Edge Bleed**:
  - Automatic `.mtl` material & `map_Kd` texture loading (PNG, BMP, PPM) for Wavefront `.obj` models, plus a built-in **Texturierter Würfel** sample model with a 6-face procedural craft-dice atlas.
  - Toggleable 3D/2D texture rendering, configurable cut-edge bleed (`Beschnitt (Bleed)` in mm) to avoid white edges after cutting, and configurable export texture resolution (`DPI`).
- **Self-Contained `.foldcraft` Projects (`Ctrl+S` / `Ctrl+O`)**:
  - Save and reload complete projects including mesh geometry, materials, embedded Base64 PNG textures, UV coordinates, scaling/paper/flap settings, manual Cut/Join seam edits, per-seam flap overrides, and custom 2D island positions/rotations. Drag-and-drop `.obj`, `.stl`, or `.foldcraft` files directly onto the window.
- **Scale & Multi-Page PDF / SVG Print Export (`Ctrl+P` / `Ctrl+E`)**:
  - Target scaling by Height, Width, or Depth in mm.
  - Paper presets (`A4`, `A3`, `Letter`) plus custom paper dimensions & margins.
  - Pure-Rust 1:1 millimeter-scale multi-page `.pdf` export with embedded UV textures + bleed (`/SMask` alpha masks), tinted flaps, corner registration marks, fold-angle threshold filter (`Falten ab Winkel`), configurable line weights, 50 mm printer calibration bar, and automatic empty-page skipping.

## Quick Start

### 1. Run the Native Desktop App (Windows / macOS / Linux)
Requires Rust 1.95+ and internet access on the first build to download `eframe` (`wgpu`) and `rfd`:

```bash
cargo run --manifest-path crates/foldcraft-app/Cargo.toml --release
# Or open a 3D model or project directly:
cargo run --manifest-path crates/foldcraft-app/Cargo.toml --release -- examples/textured_cube.foldcraft
```

> **Linux build dependencies (Ubuntu/Debian):**
> `sudo apt-get install libxcb-render0-dev libxcb-shape0-dev libxcb-xfixes0-dev libxkbcommon-dev libgtk-3-dev`

Cross-platform release builds for Windows (`x86_64`), macOS (`arm64`), and Linux (`x86_64`) are automated via [`.github/workflows/release.yml`](.github/workflows/release.yml).

### 2. Core Workspace Tests & Headless CLI (100% Zero-Dependency Offline)

```bash
# Run all tests & strict Clippy lints
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings

# Generate and unfold sample models to SVG, multi-page 1:1 PDF, OBJ+MTL+PNG, or .foldcraft project
cargo run -p foldcraft-cli -- sample textured-cube --size 40 --color-flaps --bleed-mm 1.5 -o examples/textured_cube.pdf
cargo run -p foldcraft-cli -- sample textured-cube --size 40 -o examples/textured_cube.foldcraft
cargo run -p foldcraft-cli -- sample textured-cube --size 40 -o examples/textured_cube.obj
cargo run -p foldcraft-cli -- sample icosahedron --size 80 -o examples/icosahedron.pdf

# Inspect and unfold your own OBJ (+ .mtl), STL, or .foldcraft file
cargo run -p foldcraft-cli -- inspect model.obj
cargo run -p foldcraft-cli -- unfold model.obj \
  --height-mm 120 \
  --page-size a4 \
  --margin-mm 12 \
  --flap-width 6 \
  --bleed-mm 1.5 \
  --color-flaps \
  --fold-threshold-deg 5 \
  -o pattern.pdf

# Render a headless 3D+2D Split-View preview SVG
cargo run -p foldcraft-cli -- preview icosahedron -o examples/split_preview_icosahedron.svg
```

### CLI Options (`unfold` & `sample`)
- `-o, --output <path>`: Output file (`.svg`, `.pdf`, or `.foldcraft`; `sample` also writes `.obj` + `.mtl` + `.png` and `.stl`).
- `--height-mm <mm>`: Scale model to exact physical height in millimeters.
- `--page-size <a4|a3|letter>` & `--margin-mm <mm>`: Paper format and printable margin.
- `--flap-width <mm>`, `--no-flaps`, `--color-flaps`, `--no-edge-ids`: Glue flap geometry, tinting, and pair numbers.
- `--bleed-mm <mm>`, `--no-textures`: Cut-edge bleed dilation around UV-baked islands and texture toggle.
- `--fold-threshold-deg <deg>`: Hide nearly flat interior fold lines below threshold (default `5°`).
- `--no-reg-marks`, `--no-header`: Toggle PDF registration marks and header/footer + 50 mm test bar.

## Line & Color Legend
- **Solid black (`#cut-lines`)**: 2D exterior cut boundaries & outer glue-flap contours
- **Solid orange (3D viewport)**: Highlighted cut seams on the 3D model
- **Dashed red (`#mountain-folds`)**: Convex mountain folds (Bergfalten)
- **Dash-dot blue (`#valley-folds`)**: Concave valley folds (Talfalten)
- **Dotted gray (`#flat-folds`)**: Optional coplanar interior seams (`--show-flat`)
