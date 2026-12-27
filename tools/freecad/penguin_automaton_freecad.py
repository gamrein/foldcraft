#!/usr/bin/env python3
"""
FreeCAD Parametric B-Rep Generator:
Flapping Penguin Cam Automaton v2.1 (units: 1:1 mm)

Mirror of `build_penguin_automaton_v2.py` using native FreeCAD `Part` B-Rep solids
with true boolean cuts (every shaft bore, handle bore, pivot bore, deck slot, guide
collar, open-bottom torso, and side wing slot is geometrically exact).

Usage in FreeCAD (Windows / macOS / Linux):
  Option A (GUI): File -> Open (or Macro -> Execute Macro) -> select this file.
                  It builds the 24 named solids, colors them, saves
                  `penguin_automaton_v2.FCStd` and exports `penguin_automaton_v2.step`
                  next to this script.
  Option B (CLI): freecadcmd penguin_automaton_freecad.py

Afterwards, run `animate_penguin_automaton.FCMacro` inside FreeCAD for interactive
live kinematic testing (Play/Pause, speed, 0-360 deg crank slider, X-ray transparency).
"""

from __future__ import annotations

import math
import os
import sys

try:
    import FreeCAD as App
    import Part
except ImportError as exc:
    raise SystemExit(
        "Dieses Skript muss in FreeCAD (GUI oder freecadcmd) ausgefuehrt werden."
    ) from exc

# ---------------------------------------------------------------------------
# Shared Exact Parametric Dimensions (mm) - identical to build_penguin_automaton_v2.py
# ---------------------------------------------------------------------------

WALL_T = 1.5
BOX_HALF_X = 40.0
BOX_HALF_Y = 28.0
BOX_H = 54.0
DECK_BOT = BOX_H - WALL_T  # 52.5 mm

AXLE_Z = 26.0
AXLE_R = 4.0       # Ø 8.0 mm shaft
AXLE_BORE_R = 4.2  # Ø 8.4 mm bearing bore
AXLE_X0 = -46.0
AXLE_X1 = 61.5

CAM_R = 14.5       # eccentric disc radius
CAM_E = 4.5        # eccentricity => 9.0 mm vertical stroke (36.0 .. 45.0 mm)
CAM_HALF_W = 6.0   # 12 mm wide cam drum

CRANK_X0 = 58.0
CRANK_X1 = 60.0    # 2.0 mm crank arm thickness
CRANK_THROW = 22.0 # handle center at z = 48.0 mm
HANDLE_R = 3.0     # Ø 6.0 mm handle
HANDLE_X1 = 78.0

CAM_NEUTRAL_TOP = AXLE_Z + CAM_R  # 40.5 mm
FOOT_T = 1.5
FOOT_HALF_X = 10.0
FOOT_HALF_Y = 11.5
STEM_HALF_X = 3.0
STEM_HALF_Y = 1.5

GUIDE_Z0 = 47.5    # 1.0 mm clear above follower foot top at TDC (46.5 mm)
GUIDE_Z1 = DECK_BOT

PIVOT_X = 14.0
PIVOT_Z = 100.0
PIVOT_PIN_R = 1.0      # Ø 2.0 mm pivot axle (toothpick / brass wire / rolled pin)
PIVOT_BORE_R = 1.15    # Ø 2.3 mm bearing bore in wing & carrier
INNER_ARM_LEN = 10.0   # pivot (14.0) -> inner drive tip (4.0)
DRIVE_PIN_X = PIVOT_X - INNER_ARM_LEN  # 4.0 mm
DRIVE_PIN_R = 1.15
YOKE_HALF_GAP = 1.6    # 3.2 mm vertical slot height
YOKE_BAR_T = 1.5
YOKE_HALF_X = 9.5      # 2.0 mm clear of shoulder carrier (x >= 11.5)
YOKE_BRIDGE_HALF_X = 1.8
YOKE_HALF_Y = 2.2
WING_T = 1.5
WING_TIP_X = 50.0

COLORS: dict[str, tuple[float, float, float]] = {
    "GlacierIce": (0.72, 0.88, 0.96),
    "GlacierTop": (0.90, 0.96, 1.00),
    "CardboardShaft": (0.82, 0.72, 0.56),
    "CamOrange": (0.94, 0.52, 0.18),
    "PenguinBlack": (0.15, 0.17, 0.21),
    "PenguinWhite": (0.96, 0.97, 0.98),
    "PenguinYellow": (0.97, 0.72, 0.12),
}


def make_box(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float) -> Part.Shape:
    return Part.makeBox(x1 - x0, y1 - y0, z1 - z0, App.Vector(x0, y0, z0))


def make_cyl_x(x0: float, x1: float, cy: float, cz: float, r: float) -> Part.Shape:
    return Part.makeCylinder(r, x1 - x0, App.Vector(x0, cy, cz), App.Vector(1, 0, 0))


def make_cyl_y(y0: float, y1: float, cx: float, cz: float, r: float) -> Part.Shape:
    return Part.makeCylinder(r, y1 - y0, App.Vector(cx, y0, cz), App.Vector(0, 1, 0))


def add_part(
    doc: App.Document,
    label: str,
    shape: Part.Shape,
    mat_name: str,
    group: App.DocumentObject | None = None,
) -> App.DocumentObject:
    safe_name = f"P_{label}".replace("-", "_")
    obj = doc.addObject("Part::Feature", safe_name)
    obj.Label = label
    obj.Shape = shape
    if group is not None:
        group.addObject(obj)
    if App.GuiUp:
        obj.ViewObject.ShapeColor = COLORS[mat_name]
        obj.ViewObject.LineWidth = 1.0
    return obj


def build_wing_shape(sign: float) -> Part.Shape:
    pts_xz = [
        (sign * (DRIVE_PIN_X - DRIVE_PIN_R), PIVOT_Z - 1.3),
        (sign * 10.5, PIVOT_Z - 3.0),
        (sign * 14.0, PIVOT_Z - 5.2),
        (sign * 20.0, PIVOT_Z - 4.6),
        (sign * 34.0, PIVOT_Z - 4.6),
        (sign * WING_TIP_X, PIVOT_Z - 2.6),
        (sign * WING_TIP_X, PIVOT_Z + 2.6),
        (sign * 34.0, PIVOT_Z + 4.6),
        (sign * 20.0, PIVOT_Z + 4.6),
        (sign * 14.0, PIVOT_Z + 5.2),
        (sign * 10.5, PIVOT_Z + 3.0),
        (sign * (DRIVE_PIN_X - DRIVE_PIN_R), PIVOT_Z + 1.3),
    ]
    vecs = [App.Vector(x, -WING_T * 0.5, z) for x, z in pts_xz]
    vecs.append(vecs[0])
    wire = Part.makePolygon(vecs)
    face = Part.Face(wire)
    solid = face.extrude(App.Vector(0, WING_T, 0))
    bore = make_cyl_y(-WING_T, WING_T, sign * PIVOT_X, PIVOT_Z, PIVOT_BORE_R)
    return solid.cut(bore)


def build_penguin_torso_shape() -> Part.Shape:
    """
    Hollow, open-bottom octagonal penguin shell (1.2 mm wall thickness) standing
    flush on z = 54.0 mm, with real boolean-cut left/right wing slots (z = 89..110 mm).
    """
    rings_spec = [
        (54.0, 21.0, 17.0),
        (72.0, 23.0, 18.5),
        (89.0, 22.0, 17.5),
        (110.0, 19.5, 16.0),
        (124.0, 16.5, 15.0),
        (135.0, 9.5, 9.0),
    ]
    wall = 1.2
    n_seg = 8

    def ring_wire(z: float, rx: float, ry: float) -> Part.Wire:
        pts = []
        for k in range(n_seg):
            ang = 2.0 * math.pi * k / n_seg - math.pi / n_seg
            pts.append(App.Vector(rx * math.cos(ang), ry * math.sin(ang), z))
        pts.append(pts[0])
        return Part.makePolygon(pts)

    outer_wires = [ring_wire(z, rx, ry) for z, rx, ry in rings_spec]
    # Extend the exact octagonal inner loft 1 mm below z=54.0 for a clean open bottom
    # without chewing through the diagonal corners, and stop 1.5 mm below the roof.
    inner_spec = [(53.0, 21.0 - wall, 17.0 - wall)] + [
        (z, rx - wall, ry - wall) for z, rx, ry in rings_spec[:-1]
    ] + [(133.5, 9.5 - wall, 9.0 - wall)]
    inner_wires = [ring_wire(z, rx, ry) for z, rx, ry in inner_spec]
    outer_loft = Part.makeLoft(outer_wires, True, True)
    inner_loft = Part.makeLoft(inner_wires, True, True)
    shell = outer_loft.cut(inner_loft)
    # Cut REAL open left and right wing slots: z = 89..110 mm, y = -6.5..6.5 mm
    slot_l = make_box(-28.0, -14.0, -6.5, 6.5, 89.0, 110.0)
    slot_r = make_box(14.0, 28.0, -6.5, 6.5, 89.0, 110.0)
    return shell.cut(slot_l).cut(slot_r)


def build_beak_shape() -> Part.Shape:
    b0 = App.Vector(-5.0, -14.5, 118.0)
    b1 = App.Vector(5.0, -14.5, 118.0)
    b2 = App.Vector(0.0, -14.5, 124.5)
    tip = App.Vector(0.0, -26.0, 119.5)
    faces = [
        Part.Face(Part.makePolygon([b0, b2, b1, b0])),
        Part.Face(Part.makePolygon([b0, b1, tip, b0])),
        Part.Face(Part.makePolygon([b1, b2, tip, b1])),
        Part.Face(Part.makePolygon([b2, b0, tip, b2])),
    ]
    return Part.makeSolid(Part.makeShell(faces))


def build_document(doc_name: str = "PenguinAutomatonV2") -> App.Document:
    if doc_name in App.listDocuments():
        App.closeDocument(doc_name)
    doc = App.newDocument(doc_name)

    g_box = doc.addObject("App::DocumentObjectGroup", "Gehaeuse")
    g_drive = doc.addObject("App::DocumentObjectGroup", "Antrieb")
    g_mech = doc.addObject("App::DocumentObjectGroup", "Pinguin_Mechanik")

    t = WALL_T

    # 1. Glacier Box + floor + pushrod anti-tilt guide collar
    left_wall = make_box(-BOX_HALF_X, -BOX_HALF_X + t, -BOX_HALF_Y, BOX_HALF_Y, 0.0, BOX_H).cut(
        make_cyl_x(-BOX_HALF_X - 1.0, -BOX_HALF_X + t + 1.0, 0.0, AXLE_Z, AXLE_BORE_R)
    )
    add_part(doc, "01a_Gehaeuse_Wand_Links", left_wall, "GlacierIce", g_box)

    right_wall = make_box(BOX_HALF_X - t, BOX_HALF_X, -BOX_HALF_Y, BOX_HALF_Y, 0.0, BOX_H).cut(
        make_cyl_x(BOX_HALF_X - t - 1.0, BOX_HALF_X + 1.0, 0.0, AXLE_Z, AXLE_BORE_R)
    )
    add_part(doc, "01b_Gehaeuse_Wand_Rechts", right_wall, "GlacierIce", g_box)

    deck = make_box(-BOX_HALF_X, BOX_HALF_X, -BOX_HALF_Y, BOX_HALF_Y, DECK_BOT, BOX_H).cut(
        make_box(-5.0, 5.0, -2.5, 2.5, DECK_BOT - 1.0, BOX_H + 1.0)
    )
    add_part(doc, "01c_Gehaeuse_Deckel_Schlitz", deck, "GlacierTop", g_box)

    front = make_box(-BOX_HALF_X + t, BOX_HALF_X - t, -BOX_HALF_Y, -BOX_HALF_Y + t, t, DECK_BOT)
    add_part(doc, "01d_Gehaeuse_Front", front, "GlacierIce", g_box)

    back = make_box(-BOX_HALF_X + t, BOX_HALF_X - t, BOX_HALF_Y - t, BOX_HALF_Y, t, DECK_BOT)
    add_part(doc, "01e_Gehaeuse_Rueck", back, "GlacierIce", g_box)

    floor = make_box(-BOX_HALF_X + t, BOX_HALF_X - t, -BOX_HALF_Y, BOX_HALF_Y, 0.0, t)
    add_part(doc, "01f_Gehaeuse_Boden", floor, "GlacierIce", g_box)

    guide = make_box(-7.0, 7.0, -4.0, 4.0, GUIDE_Z0, GUIDE_Z1).cut(
        make_box(-5.0, 5.0, -2.5, 2.5, GUIDE_Z0 - 1.0, GUIDE_Z1 + 1.0)
    )
    add_part(doc, "01g_Stoessel_Fuehrung", guide, "GlacierTop", g_box)

    # 2. Crankshaft, eccentric cam (true circular disc + shaft bore), washers, crank arm, handle
    axle = make_cyl_x(AXLE_X0, AXLE_X1, 0.0, AXLE_Z, AXLE_R)
    add_part(doc, "02_Kurbelwelle", axle, "CardboardShaft", g_drive)

    # At phi = 0 deg, cam center is (0, +CAM_E, AXLE_Z)
    cam = make_cyl_x(-CAM_HALF_W, CAM_HALF_W, CAM_E, AXLE_Z, CAM_R).cut(
        make_cyl_x(-CAM_HALF_W - 1.0, CAM_HALF_W + 1.0, 0.0, AXLE_Z, AXLE_R)
    )
    add_part(doc, "03_Nockenscheibe", cam, "CamOrange", g_drive)

    for tag, x0 in [("Links", -BOX_HALF_X - 2.0), ("Rechts", BOX_HALF_X + 0.5)]:
        washer = make_cyl_x(x0, x0 + 1.5, 0.0, AXLE_Z, 7.5).cut(
            make_cyl_x(x0 - 1.0, x0 + 2.5, 0.0, AXLE_Z, 4.1)
        )
        add_part(doc, f"04_Stellring_{tag}", washer, "CamOrange", g_drive)

    # True boolean cuts for BOTH shaft bore (Ø 8.0 mm) AND handle bore (Ø 6.0 mm)!
    crank = (
        make_box(CRANK_X0, CRANK_X1, -6.5, 6.5, AXLE_Z - 6.5, AXLE_Z + CRANK_THROW + 6.5)
        .cut(make_cyl_x(CRANK_X0 - 1.0, CRANK_X1 + 1.0, 0.0, AXLE_Z, AXLE_R))
        .cut(make_cyl_x(CRANK_X0 - 1.0, CRANK_X1 + 1.0, 0.0, AXLE_Z + CRANK_THROW, HANDLE_R))
    )
    add_part(doc, "05_Handkurbel_Arm", crank, "PenguinYellow", g_drive)

    handle = make_cyl_x(CRANK_X0, HANDLE_X1, 0.0, AXLE_Z + CRANK_THROW, HANDLE_R)
    add_part(doc, "06_Handkurbel_Griff", handle, "PenguinYellow", g_drive)

    # 3. Single-solid Pushrod (fused follower foot + stem + C-fork yoke head)
    foot_z0 = CAM_NEUTRAL_TOP
    foot_z1 = foot_z0 + FOOT_T
    yoke_bot0 = PIVOT_Z - YOKE_HALF_GAP - YOKE_BAR_T
    yoke_bot1 = PIVOT_Z - YOKE_HALF_GAP
    yoke_top0 = PIVOT_Z + YOKE_HALF_GAP
    yoke_top1 = PIVOT_Z + YOKE_HALF_GAP + YOKE_BAR_T

    pushrod = (
        make_box(-FOOT_HALF_X, FOOT_HALF_X, -FOOT_HALF_Y, FOOT_HALF_Y, foot_z0, foot_z1)
        .fuse(make_box(-STEM_HALF_X, STEM_HALF_X, -STEM_HALF_Y, STEM_HALF_Y, foot_z1, yoke_bot0))
        .fuse(make_box(-YOKE_HALF_X, YOKE_HALF_X, -YOKE_HALF_Y, YOKE_HALF_Y, yoke_bot0, yoke_bot1))
        .fuse(make_box(-YOKE_BRIDGE_HALF_X, YOKE_BRIDGE_HALF_X, -YOKE_HALF_Y, YOKE_HALF_Y, yoke_bot1, yoke_top0))
        .fuse(make_box(-YOKE_HALF_X, YOKE_HALF_X, -YOKE_HALF_Y, YOKE_HALF_Y, yoke_top0, yoke_top1))
    ).removeSplitter()
    add_part(doc, "07_Stoessel_Gestaenge", pushrod, "CardboardShaft", g_mech)

    # 4. Shoulder pivot carrier bearing walls + fixed pivot axles
    for tag, sign in [("Links", -1.0), ("Rechts", 1.0)]:
        px0 = min(sign * 10.5, sign * 17.5)
        px1 = max(sign * 10.5, sign * 17.5)
        bore_y = make_cyl_y(-8.0, 8.0, sign * PIVOT_X, PIVOT_Z, PIVOT_BORE_R)
        c_front = make_box(px0, px1, -6.5, -5.0, BOX_H, 107.0).cut(bore_y)
        c_back = make_box(px0, px1, 5.0, 6.5, BOX_H, 107.0).cut(bore_y)
        add_part(doc, f"07b_Traeger_{tag}_Vorne", c_front, "GlacierTop", g_mech)
        add_part(doc, f"07b_Traeger_{tag}_Hinten", c_back, "GlacierTop", g_mech)

        pin = make_cyl_y(-8.0, 8.0, sign * PIVOT_X, PIVOT_Z, PIVOT_PIN_R)
        add_part(doc, f"07c_Fluegel_Achse_{tag}", pin, "CamOrange", g_mech)

    # 5. Single-piece continuous wing levers
    for tag, sign in [("Links", -1.0), ("Rechts", 1.0)]:
        add_part(doc, f"10_Fluegel_{tag}", build_wing_shape(sign), "PenguinBlack", g_mech)

    # 6. Hollow open-bottom penguin torso with real side wing slots + beak
    add_part(doc, "08_Pinguin_Koerper", build_penguin_torso_shape(), "PenguinBlack", g_mech)
    add_part(doc, "09_Pinguin_Schnabel", build_beak_shape(), "PenguinYellow", g_mech)

    doc.recompute()

    # Determine output folder (next to this script, fallback to home dir)
    try:
        out_dir = os.path.dirname(os.path.abspath(__file__))
    except NameError:
        out_dir = os.path.expanduser("~")

    fcstd_path = os.path.join(out_dir, "penguin_automaton_v2.FCStd")
    step_path = os.path.join(out_dir, "penguin_automaton_v2.step")
    doc.saveAs(fcstd_path)

    all_shapes = [o for o in doc.Objects if o.isDerivedFrom("Part::Feature")]
    # Use ImportGui / Import (XCAF) so STEP preserves component Labels & colors!
    # (`Part.export` strips all names and writes "Open CASCADE STEP translator".)
    exported_with_names = False
    try:
        if App.GuiUp:
            import ImportGui

            ImportGui.export(all_shapes, step_path)
        else:
            import Import

            Import.export(all_shapes, step_path)
        exported_with_names = True
    except Exception as exc:
        App.Console.PrintWarning(f"Import.export Fallback auf Part.export: {exc}\n")
        Part.export(all_shapes, step_path)

    App.Console.PrintMessage(f"Gespeichert: {fcstd_path}\n")
    mode_lbl = "mit Bauteilnamen" if exported_with_names else "ohne Bauteilnamen (Fallback)"
    App.Console.PrintMessage(f"STEP exportiert ({mode_lbl}): {step_path} ({len(all_shapes)} Bauteile)\n")

    if App.GuiUp:
        import FreeCADGui as Gui

        Gui.activeDocument().activeView().viewAxonometric()
        Gui.SendMsgToActiveView("ViewFit")

    return doc


if __name__ == "__main__":
    build_document()
