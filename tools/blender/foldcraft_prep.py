"""
FoldCraft Blender Preparation & Export Script (Blender 3.x / 4.x)
=================================================================

Prepares selected mesh objects (or all visible mesh objects in CLI mode) for
papercraft unfolding in FoldCraft WITHOUT modifying the original objects:

1. Duplicates each target mesh object.
2. Applies all modifiers and object scale/rotation transforms.
3. Merges duplicate vertices within each object.
4. Runs Decimate (Planar) with a configurable angle limit to turn nearly-flat
   triangle/quad regions into large clean faces.
5. Optionally runs Decimate (Collapse) when ``collapse_ratio < 1.0``.
6. Flattens quads with ``make_planar_faces`` so quads stay truly planar (0° twist).
7. Exports a single ``.obj`` + ``.mtl`` with:
   - Triangulate Faces = OFF  (preserves real quads for FoldCraft!)
   - Export Objects = ON      (preserves named ``o`` components!)
   - Export Materials = ON    (preserves materials & textures!)
8. Deletes the temporary copies so your Blender scene stays untouched.

Usage (inside Blender Scripting Tab)
------------------------------------
1. Select the objects you want to export.
2. Adjust the defaults in ``CONFIG`` below if needed.
3. Click "Run Script".

Usage (CLI / Headless)
----------------------
    blender --background model.blend --python tools/blender/foldcraft_prep.py -- \\
        output.obj --angle 10 --ratio 1.0 --planar-iters 4
"""

from __future__ import annotations

import math
import os
import sys
import bpy  # type: ignore[import-not-found]


CONFIG = {
    # Output OBJ path (relative paths are resolved next to the .blend file or cwd).
    "output_path": "foldcraft_export.obj",
    # Angle limit (degrees) for Planar Decimate (merges nearly-flat edges).
    "planar_angle_deg": 10.0,
    # Optional Collapse Decimate ratio (1.0 = disabled, e.g. 0.5 = halve remaining faces).
    "collapse_ratio": 1.0,
    # Iterations for Edit Mode -> Mesh -> Clean Up -> Make Planar Faces (0 = disabled).
    "planar_iterations": 4,
    # Vertex merge distance in Blender units (0.0001 works well for meter-scale scenes).
    "merge_distance": 1e-4,
    # Preserve UV seams during Collapse Decimate.
    "delimit_uv": True,
}


def parse_cli_overrides(cfg: dict) -> dict:
    """Parses optional arguments after ``--`` when invoked via Blender CLI."""
    if "--" not in sys.argv:
        return cfg
    args = sys.argv[sys.argv.index("--") + 1 :]
    out = dict(cfg)
    i = 0
    while i < len(args):
        tok = args[i]
        if tok == "--angle" and i + 1 < len(args):
            out["planar_angle_deg"] = float(args[i + 1])
            i += 2
        elif tok == "--ratio" and i + 1 < len(args):
            out["collapse_ratio"] = float(args[i + 1])
            i += 2
        elif tok == "--planar-iters" and i + 1 < len(args):
            out["planar_iterations"] = int(args[i + 1])
            i += 2
        elif tok == "--merge" and i + 1 < len(args):
            out["merge_distance"] = float(args[i + 1])
            i += 2
        elif not tok.startswith("-"):
            out["output_path"] = tok
            i += 1
        else:
            i += 1
    return out


def resolve_output_path(path: str) -> str:
    if os.path.isabs(path):
        return path
    blend_path = bpy.data.filepath
    base = os.path.dirname(blend_path) if blend_path else os.getcwd()
    return os.path.abspath(os.path.join(base, path))


def select_only(objs: list) -> None:
    bpy.ops.object.select_all(action="DESELECT")
    for obj in objs:
        obj.select_set(True)
    if objs:
        bpy.context.view_layer.objects.active = objs[0]


def prepare_copy(src_obj, cfg: dict):
    """Creates a clean, simplified, planarized temporary copy of ``src_obj``."""
    dup = src_obj.copy()
    dup.data = src_obj.data.copy()
    dup.name = src_obj.name
    # Give the copy a deterministic clean name so OBJ exports the exact component name.
    orig_name = src_obj.name
    src_obj.name = f"__foldcraft_orig_{orig_name}"
    dup.name = orig_name
    bpy.context.collection.objects.link(dup)

    select_only([dup])
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)

    # Apply existing modifiers cleanly before decimating.
    for mod in list(dup.modifiers):
        try:
            bpy.ops.object.modifier_apply(modifier=mod.name)
        except RuntimeError:
            dup.modifiers.remove(mod)

    # Step 1: Planar Decimate (removes flat triangulation & merges coplanar faces).
    if cfg["planar_angle_deg"] > 0.0:
        mod = dup.modifiers.new(name="FC_PlanarDecimate", type="DECIMATE")
        mod.decimate_type = "DISSOLVE"
        mod.angle_limit = math.radians(float(cfg["planar_angle_deg"]))
        mod.use_dissolve_boundaries = False
        if cfg["delimit_uv"]:
            mod.delimit = {"UV", "MATERIAL", "SHARP"}
        bpy.ops.object.modifier_apply(modifier=mod.name)

    # Step 2: Optional Collapse Decimate if a target ratio < 1.0 was requested.
    ratio = float(cfg["collapse_ratio"])
    if 0.0 < ratio < 0.999:
        mod = dup.modifiers.new(name="FC_CollapseDecimate", type="DECIMATE")
        mod.decimate_type = "COLLAPSE"
        mod.ratio = max(0.02, min(1.0, ratio))
        bpy.ops.object.modifier_apply(modifier=mod.name)

    # Step 3: Edit-mode cleanup (merge doubles + make quads genuinely planar).
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    if cfg["merge_distance"] > 0.0:
        bpy.ops.mesh.remove_doubles(threshold=float(cfg["merge_distance"]))
    iters = int(cfg["planar_iterations"])
    if iters > 0:
        bpy.ops.mesh.face_make_planar(factor=1.0, repeat=iters)
    bpy.ops.object.mode_set(mode="OBJECT")

    return dup, orig_name


def export_obj(objs: list, out_path: str) -> None:
    select_only(objs)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    # Blender 4.x uses wm.obj_export; Blender 3.x may have export_scene.obj.
    if hasattr(bpy.ops.wm, "obj_export"):
        bpy.ops.wm.obj_export(
            filepath=out_path,
            export_selected_objects=True,
            export_triangulated_mesh=False,
            export_materials=True,
            export_uv=True,
            export_normals=True,
            export_object_groups=True,
            forward_axis="NEGATIVE_Z",
            up_axis="Y",
        )
    else:
        bpy.ops.export_scene.obj(
            filepath=out_path,
            use_selection=True,
            use_triangles=False,
            use_materials=True,
            use_uvs=True,
            use_normals=True,
            use_mesh_modifiers=False,
            use_blen_objects=True,
            axis_forward="-Z",
            axis_up="Y",
        )


def main() -> None:
    cfg = parse_cli_overrides(CONFIG)
    out_path = resolve_output_path(cfg["output_path"])

    targets = [obj for obj in bpy.context.selected_objects if obj.type == "MESH"]
    if not targets:
        targets = [obj for obj in bpy.context.visible_objects if obj.type == "MESH"]
    if not targets:
        raise RuntimeError("No mesh objects selected or visible to export.")

    copies: list[tuple] = []
    try:
        for src in targets:
            dup, orig_name = prepare_copy(src, cfg)
            copies.append((src, dup, orig_name))

        dup_objs = [dup for _, dup, _ in copies]
        export_obj(dup_objs, out_path)

        total_polys = sum(len(obj.data.polygons) for obj in dup_objs)
        print(
            f"[FoldCraft] Exported {len(dup_objs)} component(s), "
            f"{total_polys} polygon(s) (quads preserved) -> {out_path}"
        )
    finally:
        # Remove temporary copies and restore original object names.
        for src, dup, orig_name in copies:
            mesh_data = dup.data
            bpy.data.objects.remove(dup, do_unlink=True)
            if mesh_data and mesh_data.users == 0:
                bpy.data.meshes.remove(mesh_data)
            src.name = orig_name
        select_only(targets)


if __name__ == "__main__":
    main()
