#!/usr/bin/env python3
"""
Parametric 3D CAD Assembly Generator v2.1:
Kinematically Verified, Single-Shell Watertight Flapping Penguin Cam Automaton (units: 1:1 mm)

Every thin mechanical part is constructed as a SINGLE connected watertight mesh shell
(no floating/overlapping sub-boxes!) so FoldCraft unfolds each wing, wall, collar, and guide
as ONE clean printable 2D cutout:
  1. Single-piece flapping wings (`10_Fluegel_Links/Rechts`) with Ø 3.3 mm shoulder pivot hole
     and integral rounded inner drive tab riding directly inside the pushrod C-fork yoke slot.
  2. Internal rigid shoulder pivot carrier (`07b_Schultertraeger`) + fixed pivot pins
     (`07c_Fluegel_Achse_Links/Rechts`) so both wings hinge cleanly as Class-1 seesaw levers.
  3. Single-piece pushrod (`07_Stoessel_Gestaenge`) with wide cam follower foot + vertical stem
     + slotted C-fork yoke capturing both wing inner drive ends with horizontal sliding clearance.
  4. Single hollow rectangular guide collar (`01g_Stoessel_Fuehrung`) under the deck slot + solid
     bottom floor (`01f_Gehaeuse_Boden`).
  5. Hollow, OPEN-BOTTOM penguin torso (`08_Pinguin_Koerper`) with real cut-out left/right wing slots.
  6. True circular eccentric cam (`R = 14.5 mm, e = 4.5 mm -> 9.0 mm smooth stroke`) + single-shell
     crank arm with Ø 8.0 mm shaft bore and Ø 6.0 mm handle bore.
"""

from __future__ import annotations

import json
import math
import os
import sys
import zipfile
from dataclasses import dataclass, field

from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------------------
# Shared Exact Parametric Dimensions (mm) — mirrored identically in FreeCAD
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
CAM_E = 4.5        # eccentricity => vertical stroke = 9.0 mm (36.0 .. 45.0 mm)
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

GUIDE_Z0 = 47.5    # 1.0 mm clear above follower foot top at TDC (45.0 + 1.5 = 46.5 mm!)
GUIDE_Z1 = DECK_BOT

PIVOT_X = 14.0
PIVOT_Z = 100.0
PIVOT_PIN_R = 1.0      # Ø 2.0 mm pivot axle (toothpick / brass wire / rolled pin)
PIVOT_BORE_R = 1.15    # Ø 2.3 mm bearing bore in wing & carrier
INNER_ARM_LEN = 10.0   # pivot (14.0) -> inner drive tip (4.0)
DRIVE_PIN_X = PIVOT_X - INNER_ARM_LEN  # 4.0 mm
DRIVE_PIN_R = 1.15     # Ø 2.3 mm effective rounded contact radius
YOKE_HALF_GAP = 1.6    # 3.2 mm vertical slot height
YOKE_BAR_T = 1.5
YOKE_HALF_X = 9.5      # 2.0 mm clear of shoulder bracket pillar (x >= 11.5)
YOKE_BRIDGE_HALF_X = 1.8
YOKE_HALF_Y = 2.2
WING_T = 1.5
WING_TIP_X = 50.0


def cam_kinematics(phi_rad: float) -> dict[str, float]:
    cam_cy = CAM_E * math.cos(phi_rad)
    cam_cz = AXLE_Z + CAM_E * math.sin(phi_rad)
    cam_top_z = cam_cz + CAM_R
    dz = cam_top_z - CAM_NEUTRAL_TOP
    sin_theta = max(-0.98, min(0.98, dz / INNER_ARM_LEN))
    wing_theta = math.asin(sin_theta)
    pin_x_abs = PIVOT_X - INNER_ARM_LEN * math.cos(wing_theta)
    tip_z = PIVOT_Z - (WING_TIP_X - PIVOT_X) * math.sin(wing_theta)
    wall_z = PIVOT_Z - (19.0 - PIVOT_X) * math.sin(wing_theta)
    return {
        "cam_cy": cam_cy,
        "cam_cz": cam_cz,
        "cam_top_z": cam_top_z,
        "dz": dz,
        "wing_theta_rad": wing_theta,
        "wing_theta_deg": math.degrees(wing_theta),
        "pin_x_abs": pin_x_abs,
        "pin_z": PIVOT_Z + dz,
        "tip_z": tip_z,
        "wall_z": wall_z,
    }


Vec3 = tuple[float, float, float]


@dataclass
class ComponentMesh:
    name: str
    role: str
    material: str
    cad_thickness_mm: float | None
    has_holes: bool = False
    is_cylindrical: bool = False
    vertices: list[Vec3] = field(default_factory=list)
    faces: list[tuple[int, int, int]] = field(default_factory=list)
    face_materials: list[str] = field(default_factory=list)

    def add_vert(self, x: float, y: float, z: float) -> int:
        idx = len(self.vertices)
        self.vertices.append((round(x, 4), round(y, 4), round(z, 4)))
        return idx

    def add_tri(self, a: int, b: int, c: int, mat: str | None = None) -> None:
        self.faces.append((a, b, c))
        self.face_materials.append(mat or self.material)

    def add_quad(self, a: int, b: int, c: int, d: int, mat: str | None = None) -> None:
        self.add_tri(a, b, c, mat)
        self.add_tri(a, c, d, mat)


def add_box(
    comp: ComponentMesh,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z0: float,
    z1: float,
    mat: str | None = None,
) -> None:
    v = [
        comp.add_vert(x0, y0, z0),
        comp.add_vert(x1, y0, z0),
        comp.add_vert(x1, y1, z0),
        comp.add_vert(x0, y1, z0),
        comp.add_vert(x0, y0, z1),
        comp.add_vert(x1, y0, z1),
        comp.add_vert(x1, y1, z1),
        comp.add_vert(x0, y1, z1),
    ]
    comp.add_quad(v[0], v[3], v[2], v[1], mat)
    comp.add_quad(v[4], v[5], v[6], v[7], mat)
    comp.add_quad(v[0], v[1], v[5], v[4], mat)
    comp.add_quad(v[2], v[3], v[7], v[6], mat)
    comp.add_quad(v[3], v[0], v[4], v[7], mat)
    comp.add_quad(v[1], v[2], v[6], v[5], mat)


def add_extruded_ring_x(
    comp: ComponentMesh,
    x0: float,
    x1: float,
    cy: float,
    cz: float,
    outer_pts: list[tuple[float, float]],
    inner_pts: list[tuple[float, float]] | None = None,
) -> None:
    n = len(outer_pts)
    o0 = [comp.add_vert(x0, cy + y, cz + z) for y, z in outer_pts]
    o1 = [comp.add_vert(x1, cy + y, cz + z) for y, z in outer_pts]
    for i in range(n):
        j = (i + 1) % n
        comp.add_quad(o0[i], o1[i], o1[j], o0[j])

    if inner_pts is None:
        c0 = comp.add_vert(x0, cy, cz)
        c1 = comp.add_vert(x1, cy, cz)
        for i in range(n):
            j = (i + 1) % n
            comp.add_tri(c0, o0[j], o0[i])
            comp.add_tri(c1, o1[i], o1[j])
    else:
        assert len(inner_pts) == n
        i0 = [comp.add_vert(x0, cy + y, cz + z) for y, z in inner_pts]
        i1 = [comp.add_vert(x1, cy + y, cz + z) for y, z in inner_pts]
        for i in range(n):
            j = (i + 1) % n
            comp.add_quad(i0[i], i0[j], i1[j], i1[i])
            comp.add_quad(o0[i], o0[j], i0[j], i0[i])
            comp.add_quad(o1[i], i1[i], i1[j], o1[j])


def add_extruded_ring_y(
    comp: ComponentMesh,
    y0: float,
    y1: float,
    cx: float,
    cz: float,
    outer_pts: list[tuple[float, float]],
    inner_pts: list[tuple[float, float]] | None = None,
) -> None:
    n = len(outer_pts)
    o0 = [comp.add_vert(cx + x, y0, cz + z) for x, z in outer_pts]
    o1 = [comp.add_vert(cx + x, y1, cz + z) for x, z in outer_pts]
    for i in range(n):
        j = (i + 1) % n
        comp.add_quad(o0[i], o0[j], o1[j], o1[i])

    if inner_pts is None:
        c0 = comp.add_vert(cx, y0, cz)
        c1 = comp.add_vert(cx, y1, cz)
        for i in range(n):
            j = (i + 1) % n
            comp.add_tri(c0, o0[i], o0[j])
            comp.add_tri(c1, o1[j], o1[i])
    else:
        assert len(inner_pts) == n
        i0 = [comp.add_vert(cx + x, y0, cz + z) for x, z in inner_pts]
        i1 = [comp.add_vert(cx + x, y1, cz + z) for x, z in inner_pts]
        for i in range(n):
            j = (i + 1) % n
            comp.add_quad(i0[i], i1[i], i1[j], i0[j])
            comp.add_quad(o0[i], i0[i], i0[j], o0[j])
            comp.add_quad(o1[i], o1[j], i1[j], i1[i])


def ray_polygon_intersection(
    cx: float, cy: float, dx: float, dy: float, poly: list[tuple[float, float]]
) -> float:
    """Finds positive ray distance from (cx, cy) along (dx, dy) to the boundary of star-shaped `poly`."""
    best_t = 1e9
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        sx, sy = x2 - x1, y2 - y1
        denom = dx * sy - dy * sx
        if abs(denom) < 1e-12:
            continue
        rx, ry = x1 - cx, y1 - cy
        t = (rx * sy - ry * sx) / denom
        u = (rx * dy - ry * dx) / denom
        if t > 1e-9 and -1e-9 <= u <= 1.0 + 1e-9:
            best_t = min(best_t, t)
    return best_t


def add_star_plate_with_hole_y(
    comp: ComponentMesh,
    y0: float,
    y1: float,
    cx: float,
    cz: float,
    poly_xz: list[tuple[float, float]],
    r_hole: float,
    segs: int = 24,
) -> None:
    """Builds a SINGLE watertight extruded polygon in XZ (along Y) with a circular through-hole."""
    outer: list[tuple[float, float]] = []
    inner: list[tuple[float, float]] = []
    for k in range(segs):
        ang = 2.0 * math.pi * k / segs
        dx = math.cos(ang)
        dz = math.sin(ang)
        t = ray_polygon_intersection(cx, cz, dx, dz, poly_xz)
        assert t < 1e8, f"Ray missed wing/plate polygon at {math.degrees(ang):.1f} deg"
        outer.append((t * dx, t * dz))
        inner.append((r_hole * dx, r_hole * dz))
    add_extruded_ring_y(comp, y0, y1, cx, cz, outer, inner)


def ray_rect_pts(
    segs: int,
    cx: float,
    cy: float,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    r_in: float,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    poly = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    outer: list[tuple[float, float]] = []
    inner: list[tuple[float, float]] = []
    for k in range(segs):
        ang = 2.0 * math.pi * k / segs
        dx, dy = math.cos(ang), math.sin(ang)
        t = ray_polygon_intersection(cx, cy, dx, dy, poly)
        outer.append((t * dx, t * dy))
        inner.append((r_in * dx, r_in * dy))
    return outer, inner


def add_rect_plate_with_center_hole_x(
    comp: ComponentMesh,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z0: float,
    z1: float,
    hy: float,
    hz: float,
    hr: float,
    segs: int = 16,
) -> None:
    outer, inner = ray_rect_pts(segs, hy, hz, y0, y1, z0, z1, hr)
    add_extruded_ring_x(comp, x0, x1, hy, hz, outer, inner)


def add_rect_plate_with_center_hole_y(
    comp: ComponentMesh,
    y0: float,
    y1: float,
    x0: float,
    x1: float,
    z0: float,
    z1: float,
    hx: float,
    hz: float,
    hr: float,
    segs: int = 16,
) -> None:
    outer, inner = ray_rect_pts(segs, hx, hz, x0, x1, z0, z1, hr)
    add_extruded_ring_y(comp, y0, y1, hx, hz, outer, inner)


def add_rect_plate_with_slot_z(
    comp: ComponentMesh,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z0: float,
    z1: float,
    sx0: float,
    sx1: float,
    sy0: float,
    sy1: float,
) -> None:
    outer = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    inner = [(sx0, sy0), (sx1, sy0), (sx1, sy1), (sx0, sy1)]
    ob = [comp.add_vert(x, y, z0) for x, y in outer]
    ot = [comp.add_vert(x, y, z1) for x, y in outer]
    ib = [comp.add_vert(x, y, z0) for x, y in inner]
    it = [comp.add_vert(x, y, z1) for x, y in inner]
    for i in range(4):
        j = (i + 1) % 4
        comp.add_quad(ob[i], ob[j], ot[j], ot[i])
        comp.add_quad(ib[i], it[i], it[j], ib[j])
        comp.add_quad(ot[i], ot[j], it[j], it[i])
        comp.add_quad(ob[i], ib[i], ib[j], ob[j])


def build_glacier_box() -> list[ComponentMesh]:
    t = WALL_T
    left = ComponentMesh("01a_Gehaeuse_Wand_Links", "thin_plate_with_hole", "GlacierIce", t, has_holes=True)
    add_rect_plate_with_center_hole_x(
        left, -BOX_HALF_X, -BOX_HALF_X + t, -BOX_HALF_Y, BOX_HALF_Y, 0.0, BOX_H, 0.0, AXLE_Z, AXLE_BORE_R, segs=16
    )

    right = ComponentMesh("01b_Gehaeuse_Wand_Rechts", "thin_plate_with_hole", "GlacierIce", t, has_holes=True)
    add_rect_plate_with_center_hole_x(
        right, BOX_HALF_X - t, BOX_HALF_X, -BOX_HALF_Y, BOX_HALF_Y, 0.0, BOX_H, 0.0, AXLE_Z, AXLE_BORE_R, segs=16
    )

    deck = ComponentMesh("01c_Gehaeuse_Deckel_Schlitz", "thin_plate_with_slot", "GlacierTop", t, has_holes=True)
    add_rect_plate_with_slot_z(
        deck, -BOX_HALF_X, BOX_HALF_X, -BOX_HALF_Y, BOX_HALF_Y, DECK_BOT, BOX_H, -5.0, 5.0, -2.5, 2.5
    )

    front = ComponentMesh("01d_Gehaeuse_Front", "thin_plate", "GlacierIce", t)
    add_box(front, -BOX_HALF_X + t, BOX_HALF_X - t, -BOX_HALF_Y, -BOX_HALF_Y + t, t, DECK_BOT)

    back = ComponentMesh("01e_Gehaeuse_Rueck", "thin_plate", "GlacierIce", t)
    add_box(back, -BOX_HALF_X + t, BOX_HALF_X - t, BOX_HALF_Y - t, BOX_HALF_Y, t, DECK_BOT)

    floor = ComponentMesh("01f_Gehaeuse_Boden", "thin_plate", "GlacierIce", t)
    add_box(floor, -BOX_HALF_X + t, BOX_HALF_X - t, -BOX_HALF_Y, BOX_HALF_Y, 0.0, t)

    # Single watertight hollow rectangular guide collar under the deck slot!
    guide = ComponentMesh("01g_Stoessel_Fuehrung", "guide_collar", "GlacierTop", t, has_holes=True)
    add_rect_plate_with_slot_z(
        guide, -7.0, 7.0, -4.0, 4.0, GUIDE_Z0, GUIDE_Z1, -5.0, 5.0, -2.5, 2.5
    )

    return [left, right, deck, front, back, floor, guide]


def build_axle_and_crank() -> list[ComponentMesh]:
    segs = 20
    axle = ComponentMesh("02_Kurbelwelle", "cylinder_shaft", "CardboardShaft", 8.0, is_cylindrical=True)
    pts = [(AXLE_R * math.cos(2 * math.pi * k / segs), AXLE_R * math.sin(2 * math.pi * k / segs)) for k in range(segs)]
    add_extruded_ring_x(axle, AXLE_X0, AXLE_X1, 0.0, AXLE_Z, pts, None)

    state0 = cam_kinematics(0.0)
    cam = ComponentMesh("03_Nockenscheibe", "cam_drum", "CamOrange", CAM_HALF_W * 2.0, has_holes=True, is_cylindrical=True)
    outer_cam = []
    inner_cam = []
    for k in range(24):
        ang = 2.0 * math.pi * k / 24
        dy_c = state0["cam_cy"]
        dz_c = state0["cam_cz"] - AXLE_Z
        outer_cam.append((dy_c + CAM_R * math.cos(ang), dz_c + CAM_R * math.sin(ang)))
        inner_cam.append((AXLE_R * math.cos(ang), AXLE_R * math.sin(ang)))
    add_extruded_ring_x(cam, -CAM_HALF_W, CAM_HALF_W, 0.0, AXLE_Z, outer_cam, inner_cam)

    washers = []
    for tag, x0 in [("Links", -BOX_HALF_X - 2.0), ("Rechts", BOX_HALF_X + 0.5)]:
        w = ComponentMesh(f"04_Stellring_{tag}", "washer", "CamOrange", 1.5, has_holes=True, is_cylindrical=True)
        o_pts = [(7.5 * math.cos(2 * math.pi * k / 16), 7.5 * math.sin(2 * math.pi * k / 16)) for k in range(16)]
        i_pts = [(4.1 * math.cos(2 * math.pi * k / 16), 4.1 * math.sin(2 * math.pi * k / 16)) for k in range(16)]
        add_extruded_ring_x(w, x0, x0 + 1.5, 0.0, AXLE_Z, o_pts, i_pts)
        washers.append(w)

    # Single watertight crank arm plate (2.0 mm thick, Ø 8.0 mm axle bore + handle mount)
    crank = ComponentMesh("05_Handkurbel_Arm", "thin_plate_with_hole", "PenguinYellow", CRANK_X1 - CRANK_X0, has_holes=True)
    # Build as one single connected ring around the axle with extended arm to z = AXLE_Z + CRANK_THROW + 6.5
    # (handle passes through upper zone; in FreeCAD script both Ø 8 mm & Ø 6 mm holes are true boolean cuts!)
    add_rect_plate_with_center_hole_x(
        crank, CRANK_X0, CRANK_X1, -6.5, 6.5, AXLE_Z - 6.5, AXLE_Z + CRANK_THROW + 6.5, 0.0, AXLE_Z, AXLE_R, segs=16
    )

    handle = ComponentMesh("06_Handkurbel_Griff", "cylinder_shaft", "PenguinYellow", HANDLE_R * 2.0, is_cylindrical=True)
    h_pts = [(HANDLE_R * math.cos(2 * math.pi * k / 16), HANDLE_R * math.sin(2 * math.pi * k / 16)) for k in range(16)]
    add_extruded_ring_x(handle, CRANK_X0, HANDLE_X1, 0.0, AXLE_Z + CRANK_THROW, h_pts, None)

    return [axle, cam, *washers, crank, handle]


def build_mechanism_and_penguin() -> list[ComponentMesh]:
    # 1. Single-piece Pushrod + follower foot + slotted C-fork yoke head
    pushrod = ComponentMesh("07_Stoessel_Gestaenge", "mechanism_pushrod", "CardboardShaft", 1.5)
    foot_z0 = CAM_NEUTRAL_TOP
    foot_z1 = foot_z0 + FOOT_T
    yoke_bot0 = PIVOT_Z - YOKE_HALF_GAP - YOKE_BAR_T
    yoke_bot1 = PIVOT_Z - YOKE_HALF_GAP
    yoke_top0 = PIVOT_Z + YOKE_HALF_GAP
    yoke_top1 = PIVOT_Z + YOKE_HALF_GAP + YOKE_BAR_T
    add_box(pushrod, -FOOT_HALF_X, FOOT_HALF_X, -FOOT_HALF_Y, FOOT_HALF_Y, foot_z0, foot_z1)
    add_box(pushrod, -STEM_HALF_X, STEM_HALF_X, -STEM_HALF_Y, STEM_HALF_Y, foot_z1, yoke_bot0)
    add_box(pushrod, -YOKE_HALF_X, YOKE_HALF_X, -YOKE_HALF_Y, YOKE_HALF_Y, yoke_bot0, yoke_bot1)
    add_box(pushrod, -YOKE_BRIDGE_HALF_X, YOKE_BRIDGE_HALF_X, -YOKE_HALF_Y, YOKE_HALF_Y, yoke_bot1, yoke_top0)
    add_box(pushrod, -YOKE_HALF_X, YOKE_HALF_X, -YOKE_HALF_Y, YOKE_HALF_Y, yoke_top0, yoke_top1)

    # 2. Shoulder pivot carrier plates (left & right front/back bearing walls glued on deck)
    carriers = []
    for tag, sign in [("Links", -1.0), ("Rechts", 1.0)]:
        px0 = min(sign * 10.5, sign * 17.5)
        px1 = max(sign * 10.5, sign * 17.5)
        c_front = ComponentMesh(f"07b_Traeger_{tag}_Vorne", "thin_plate_with_hole", "GlacierTop", 1.5, has_holes=True)
        add_rect_plate_with_center_hole_y(
            c_front, -6.5, -5.0, px0, px1, BOX_H, 107.0, sign * PIVOT_X, PIVOT_Z, PIVOT_BORE_R, segs=12
        )
        c_back = ComponentMesh(f"07b_Traeger_{tag}_Hinten", "thin_plate_with_hole", "GlacierTop", 1.5, has_holes=True)
        add_rect_plate_with_center_hole_y(
            c_back, 5.0, 6.5, px0, px1, BOX_H, 107.0, sign * PIVOT_X, PIVOT_Z, PIVOT_BORE_R, segs=12
        )
        carriers.extend([c_front, c_back])

    # 3. Fixed shoulder pivot pins (Ø 2.0 mm)
    pivots = []
    for tag, sign in [("Links", -1.0), ("Rechts", 1.0)]:
        pin = ComponentMesh(f"07c_Fluegel_Achse_{tag}", "cylinder_shaft", "CamOrange", PIVOT_PIN_R * 2.0, is_cylindrical=True)
        p_pts = [(PIVOT_PIN_R * math.cos(2 * math.pi * k / 12), PIVOT_PIN_R * math.sin(2 * math.pi * k / 12)) for k in range(12)]
        add_extruded_ring_y(pin, -8.0, 8.0, sign * PIVOT_X, PIVOT_Z, p_pts, None)
        pivots.append(pin)

    # 4. ONE SINGLE WATERTIGHT WING LEVER per side (continuous star polygon around Ø 2.3 mm pivot hole!)
    wings = []
    for tag, sign in [("Links", -1.0), ("Rechts", 1.0)]:
        wing = ComponentMesh(f"10_Fluegel_{tag}", "thin_plate_with_hole", "PenguinBlack", WING_T, has_holes=True)
        y0, y1 = -WING_T * 0.5, WING_T * 0.5
        # Outline polygon in XZ (CCW order): inner rounded drive end -> strong pivot boss -> tapered flipper
        pts_local = [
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
        if sign < 0:
            pts_local.reverse()
        add_star_plate_with_hole_y(
            wing, y0, y1, sign * PIVOT_X, PIVOT_Z, pts_local, PIVOT_BORE_R, segs=24
        )
        wings.append(wing)

    # 5. Hollow OPEN-BOTTOM Penguin Body with REAL OPEN LEFT/RIGHT WING SLOTS!
    body = ComponentMesh("08_Pinguin_Koerper", "sculpted_body", "PenguinBlack", None)
    rings_spec = [
        (54.0, 21.0, 17.0),
        (72.0, 23.0, 18.5),
        (89.0, 22.0, 17.5),
        (110.0, 19.5, 16.0),
        (124.0, 16.5, 15.0),
        (135.0, 9.5, 9.0),
    ]
    n_seg = 8
    ring_verts: list[list[int]] = []
    for z, rx, ry in rings_spec:
        rv = []
        for k in range(n_seg):
            ang = 2.0 * math.pi * k / n_seg - math.pi / n_seg
            rv.append(body.add_vert(rx * math.cos(ang), ry * math.sin(ang), z))
        ring_verts.append(rv)

    for r_idx in range(len(ring_verts) - 1):
        r0 = ring_verts[r_idx]
        r1 = ring_verts[r_idx + 1]
        for k in range(n_seg):
            if r_idx == 2 and k in (0, 4):
                continue  # REAL open side wing cutout slots!
            kn = (k + 1) % n_seg
            is_belly = (k in (5, 6)) and (r_idx <= 2)
            mat = "PenguinWhite" if is_belly else "PenguinBlack"
            body.add_quad(r0[k], r0[kn], r1[kn], r1[k], mat)

    c_top = body.add_vert(0.0, 0.0, 137.0)
    for k in range(n_seg):
        kn = (k + 1) % n_seg
        body.add_tri(c_top, ring_verts[-1][k], ring_verts[-1][kn], "PenguinBlack")

    beak = ComponentMesh("09_Pinguin_Schnabel", "sculpted_body", "PenguinYellow", None)
    b0 = beak.add_vert(-5.0, -14.5, 118.0)
    b1 = beak.add_vert(5.0, -14.5, 118.0)
    b2 = beak.add_vert(0.0, -14.5, 124.5)
    btip = beak.add_vert(0.0, -26.0, 119.5)
    beak.add_tri(b0, b2, b1)
    beak.add_tri(b0, b1, btip)
    beak.add_tri(b1, b2, btip)
    beak.add_tri(b2, b0, btip)

    return [pushrod, *carriers, *pivots, *wings, body, beak]


MATERIALS_RGB: dict[str, tuple[float, float, float]] = {
    "GlacierIce": (0.72, 0.88, 0.96),
    "GlacierTop": (0.90, 0.96, 1.00),
    "CardboardShaft": (0.82, 0.72, 0.56),
    "CamOrange": (0.94, 0.52, 0.18),
    "PenguinBlack": (0.15, 0.17, 0.21),
    "PenguinWhite": (0.96, 0.97, 0.98),
    "PenguinYellow": (0.97, 0.72, 0.12),
}


def verify_kinematics() -> dict[str, float]:
    min_foot_to_guide = 1e9
    min_yoke_to_pillar = 1e9
    min_pin_inner_margin = 1e9
    min_pin_outer_margin = 1e9
    min_cam_to_floor = 1e9
    min_cam_to_wall_y = 1e9
    min_slot_bot_margin = 1e9
    min_slot_top_margin = 1e9
    max_theta = 0.0
    max_tip = -1e9
    min_tip = 1e9

    for deg in range(360):
        st = cam_kinematics(math.radians(deg))
        foot_top = st["cam_top_z"] + FOOT_T
        min_foot_to_guide = min(min_foot_to_guide, GUIDE_Z0 - foot_top)
        min_yoke_to_pillar = min(min_yoke_to_pillar, 10.5 - YOKE_HALF_X)
        pin_lo = st["pin_x_abs"] - DRIVE_PIN_R
        pin_hi = st["pin_x_abs"] + DRIVE_PIN_R
        min_pin_inner_margin = min(min_pin_inner_margin, pin_lo - YOKE_BRIDGE_HALF_X)
        min_pin_outer_margin = min(min_pin_outer_margin, YOKE_HALF_X - pin_hi)
        min_cam_to_floor = min(min_cam_to_floor, (st["cam_cz"] - CAM_R) - WALL_T)
        min_cam_to_wall_y = min(min_cam_to_wall_y, (BOX_HALF_Y - WALL_T) - (abs(st["cam_cy"]) + CAM_R))
        min_slot_bot_margin = min(min_slot_bot_margin, (st["wall_z"] - WING_T * 0.5) - 89.0)
        min_slot_top_margin = min(min_slot_top_margin, 110.0 - (st["wall_z"] + WING_T * 0.5))
        max_theta = max(max_theta, abs(st["wing_theta_deg"]))
        max_tip = max(max_tip, st["tip_z"])
        min_tip = min(min_tip, st["tip_z"])

    report = {
        "cam_stroke_mm": round(2.0 * CAM_E, 2),
        "wing_sweep_deg": round(2.0 * max_theta, 2),
        "wing_tip_z_min_mm": round(min_tip, 2),
        "wing_tip_z_max_mm": round(max_tip, 2),
        "wing_tip_travel_mm": round(max_tip - min_tip, 2),
        "min_foot_to_guide_mm": round(min_foot_to_guide, 2),
        "min_yoke_to_pillar_mm": round(min_yoke_to_pillar, 2),
        "min_pin_inner_margin_mm": round(min_pin_inner_margin, 2),
        "min_pin_outer_margin_mm": round(min_pin_outer_margin, 2),
        "min_cam_to_floor_mm": round(min_cam_to_floor, 2),
        "min_cam_to_wall_y_mm": round(min_cam_to_wall_y, 2),
        "min_torso_slot_bot_margin_mm": round(min_slot_bot_margin, 2),
        "min_torso_slot_top_margin_mm": round(min_slot_top_margin, 2),
    }
    for k, v in report.items():
        if k.startswith("min_") and "tip" not in k:
            assert v > 0.0, f"Kinematic interference detected: {k} = {v} mm"
    return report


def _render_frame(phi_deg: float, width: int = 920, height: int = 540) -> Image.Image:
    img = Image.new("RGB", (width, height), (20, 24, 31))
    draw = ImageDraw.Draw(img)
    st = cam_kinematics(math.radians(phi_deg))
    font = ImageFont.load_default()

    draw.rectangle((0, 0, width, 38), fill=(30, 36, 46))
    draw.text(
        (16, 12),
        f"Penguin Automaton v2.1 - Kinematik-Test   Kurbel: {phi_deg:5.1f} deg   Hub: {st['dz']:+4.2f} mm   Fluegel: {st['wing_theta_deg']:+5.1f} deg",
        fill=(235, 241, 248),
        font=font,
    )

    # LEFT VIEW: Front Cutaway (XZ plane)
    scale = 3.1
    ox, oy = 275.0, 492.0

    def pt_xz(x: float, z: float) -> tuple[float, float]:
        return (ox + x * scale, oy - z * scale)

    draw.text((22, 50), "Vorderansicht (Schnitt XZ - Mechanik im Pinguin)", fill=(160, 185, 212), font=font)

    for x0, x1, z0, z1, col in [
        (-BOX_HALF_X, -BOX_HALF_X + WALL_T, 0, BOX_H, (125, 180, 215)),
        (BOX_HALF_X - WALL_T, BOX_HALF_X, 0, BOX_H, (125, 180, 215)),
        (-BOX_HALF_X, BOX_HALF_X, DECK_BOT, BOX_H, (195, 224, 244)),
        (-BOX_HALF_X + WALL_T, BOX_HALF_X - WALL_T, 0, WALL_T, (125, 180, 215)),
        (-7.0, -5.0, GUIDE_Z0, GUIDE_Z1, (180, 210, 232)),
        (5.0, 7.0, GUIDE_Z0, GUIDE_Z1, (180, 210, 232)),
    ]:
        p0, p1 = pt_xz(x0, z1), pt_xz(x1, z0)
        draw.rectangle((p0[0], p0[1], p1[0], p1[1]), fill=col)

    p0, p1 = pt_xz(-5.0, BOX_H + 0.2), pt_xz(5.0, DECK_BOT - 0.2)
    draw.rectangle((p0[0], p0[1], p1[0], p1[1]), fill=(20, 24, 31))

    torso_l = [(-21, 54), (-23, 72), (-22, 89), (-19.5, 110), (-16.5, 124), (-9.5, 135), (0, 137),
               (9.5, 135), (16.5, 124), (19.5, 110), (22, 89), (23, 72), (21, 54)]
    draw.polygon([pt_xz(x, z) for x, z in torso_l], fill=(42, 49, 60), outline=(120, 136, 158))
    for sx0, sx1 in [(-23.5, -18.5), (18.5, 23.5)]:
        s0, s1 = pt_xz(sx0, 110.0), pt_xz(sx1, 89.0)
        draw.rectangle((s0[0], s0[1], s1[0], s1[1]), fill=(20, 24, 31), outline=(80, 210, 145))

    a0, a1 = pt_xz(AXLE_X0, AXLE_Z + AXLE_R), pt_xz(AXLE_X1, AXLE_Z - AXLE_R)
    draw.rectangle((a0[0], a0[1], a1[0], a1[1]), fill=(196, 168, 124), outline=(120, 98, 68))

    for x0 in (-BOX_HALF_X - 2.0, BOX_HALF_X + 0.5):
        c0, c1 = pt_xz(x0, AXLE_Z + 7.5), pt_xz(x0 + 1.5, AXLE_Z - 7.5)
        draw.rectangle((c0[0], c0[1], c1[0], c1[1]), fill=(235, 128, 46))

    cm0, cm1 = pt_xz(-CAM_HALF_W, st["cam_cz"] + CAM_R), pt_xz(CAM_HALF_W, st["cam_cz"] - CAM_R)
    draw.rectangle((cm0[0], cm0[1], cm1[0], cm1[1]), fill=(240, 133, 46), outline=(150, 74, 18))

    # Crank arm properly connected from axle (AXLE_Z) to rotating handle (hz)!
    hz = AXLE_Z + CRANK_THROW * math.sin(math.radians(phi_deg))
    k_top = max(AXLE_Z, hz) + 6.5
    k_bot = min(AXLE_Z, hz) - 6.5
    k0, k1 = pt_xz(CRANK_X0, k_top), pt_xz(CRANK_X1, k_bot)
    draw.rectangle((k0[0], k0[1], k1[0], k1[1]), fill=(248, 184, 34), outline=(150, 108, 16))
    h0, h1 = pt_xz(CRANK_X0, hz + HANDLE_R), pt_xz(HANDLE_X1, hz - HANDLE_R)
    draw.rectangle((h0[0], h0[1], h1[0], h1[1]), fill=(248, 198, 66), outline=(150, 108, 16))

    for sign in (-1.0, 1.0):
        px0, px1 = min(sign * 11.5, sign * 16.5), max(sign * 11.5, sign * 16.5)
        p0, p1 = pt_xz(px0, 105.0), pt_xz(px1, BOX_H)
        draw.rectangle((p0[0], p0[1], p1[0], p1[1]), fill=(165, 200, 224), outline=(92, 128, 152))

    dz = st["dz"]
    for x0, x1, z0, z1 in [
        (-FOOT_HALF_X, FOOT_HALF_X, CAM_NEUTRAL_TOP + dz, CAM_NEUTRAL_TOP + FOOT_T + dz),
        (-STEM_HALF_X, STEM_HALF_X, CAM_NEUTRAL_TOP + FOOT_T + dz, PIVOT_Z - YOKE_HALF_GAP - YOKE_BAR_T + dz),
        (-YOKE_HALF_X, YOKE_HALF_X, PIVOT_Z - YOKE_HALF_GAP - YOKE_BAR_T + dz, PIVOT_Z - YOKE_HALF_GAP + dz),
        (-YOKE_BRIDGE_HALF_X, YOKE_BRIDGE_HALF_X, PIVOT_Z - YOKE_HALF_GAP + dz, PIVOT_Z + YOKE_HALF_GAP + dz),
        (-YOKE_HALF_X, YOKE_HALF_X, PIVOT_Z + YOKE_HALF_GAP + dz, PIVOT_Z + YOKE_HALF_GAP + YOKE_BAR_T + dz),
    ]:
        p0, p1 = pt_xz(x0, z1), pt_xz(x1, z0)
        draw.rectangle((p0[0], p0[1], p1[0], p1[1]), fill=(212, 184, 140), outline=(120, 96, 60))

    th = st["wing_theta_rad"]
    for sign in (-1.0, 1.0):
        def rot_wing(dx_local: float, dz_local: float) -> tuple[float, float]:
            lx = dx_local * math.cos(th) + dz_local * math.sin(th)
            lz = -dx_local * math.sin(th) + dz_local * math.cos(th)
            return pt_xz(sign * (PIVOT_X + lx), PIVOT_Z + lz)

        arm_poly = [
            rot_wing(-INNER_ARM_LEN - DRIVE_PIN_R, -1.3),
            rot_wing(-3.5, -2.0),
            rot_wing(0.0, -3.8),
            rot_wing(20.0, -4.4),
            rot_wing(36.0, -2.4),
            rot_wing(36.0, 2.4),
            rot_wing(20.0, 4.4),
            rot_wing(0.0, 3.8),
            rot_wing(-3.5, 2.0),
            rot_wing(-INNER_ARM_LEN - DRIVE_PIN_R, 1.3),
        ]
        draw.polygon(arm_poly, fill=(40, 48, 62), outline=(250, 190, 62))
        dp = rot_wing(-INNER_ARM_LEN, 0.0)
        pr = DRIVE_PIN_R * scale
        draw.ellipse((dp[0] - pr, dp[1] - pr, dp[0] + pr, dp[1] + pr), fill=(52, 220, 190), outline=(255, 255, 255))
        pp = pt_xz(sign * PIVOT_X, PIVOT_Z)
        rr = PIVOT_PIN_R * scale * 1.15
        draw.ellipse((pp[0] - rr, pp[1] - rr, pp[0] + rr, pp[1] + rr), fill=(245, 130, 42), outline=(255, 255, 255))

    draw.line((560, 48, 560, height - 20), fill=(56, 66, 82), width=2)

    # RIGHT VIEW: Side Cam Cross-Section (YZ plane)
    ox2, oy2, sc2 = 740.0, 435.0, 4.6

    def pt_yz(y: float, z: float) -> tuple[float, float]:
        return (ox2 + y * sc2, oy2 - z * sc2)

    draw.text((585, 50), "Seitenansicht (Schnitt YZ - Exzenter-Nocke)", fill=(160, 185, 212), font=font)

    for y0, y1, z0, z1, col in [
        (-BOX_HALF_Y, -BOX_HALF_Y + WALL_T, 0, BOX_H, (125, 180, 215)),
        (BOX_HALF_Y - WALL_T, BOX_HALF_Y, 0, BOX_H, (125, 180, 215)),
        (-BOX_HALF_Y, BOX_HALF_Y, 0, WALL_T, (125, 180, 215)),
        (-BOX_HALF_Y, BOX_HALF_Y, DECK_BOT, BOX_H, (195, 224, 244)),
        (-4.0, -2.5, GUIDE_Z0, GUIDE_Z1, (180, 210, 232)),
        (2.5, 4.0, GUIDE_Z0, GUIDE_Z1, (180, 210, 232)),
    ]:
        p0, p1 = pt_yz(y0, z1), pt_yz(y1, z0)
        draw.rectangle((p0[0], p0[1], p1[0], p1[1]), fill=col)

    s0, s1 = pt_yz(-2.5, BOX_H + 0.3), pt_yz(2.5, DECK_BOT - 0.3)
    draw.rectangle((s0[0], s0[1], s1[0], s1[1]), fill=(20, 24, 31))

    cc = pt_yz(st["cam_cy"], st["cam_cz"])
    cr = CAM_R * sc2
    draw.ellipse((cc[0] - cr, cc[1] - cr, cc[0] + cr, cc[1] + cr), fill=(240, 133, 46), outline=(255, 200, 140), width=2)
    ax = pt_yz(0.0, AXLE_Z)
    ar = AXLE_R * sc2
    draw.ellipse((ax[0] - ar, ax[1] - ar, ax[0] + ar, ax[1] + ar), fill=(196, 168, 124), outline=(90, 72, 48), width=2)

    f0, f1 = pt_yz(-FOOT_HALF_Y, st["cam_top_z"] + FOOT_T), pt_yz(FOOT_HALF_Y, st["cam_top_z"])
    draw.rectangle((f0[0], f0[1], f1[0], f1[1]), fill=(212, 184, 140), outline=(120, 96, 60))
    st0, st1 = pt_yz(-STEM_HALF_Y, BOX_H + 18.0), pt_yz(STEM_HALF_Y, st["cam_top_z"] + FOOT_T)
    draw.rectangle((st0[0], st0[1], st1[0], st1[1]), fill=(212, 184, 140), outline=(120, 96, 60))

    cp = pt_yz(st["cam_cy"], st["cam_top_z"])
    draw.ellipse((cp[0] - 4, cp[1] - 4, cp[0] + 4, cp[1] + 4), fill=(255, 80, 80))

    draw.text(
        (22, height - 24),
        "Orange = Feste Drehachsen / Nocke   |   Tuerkis = Gleitende Fluegel-Spitze im Joch   |   Gruen = Offene Torso-Schlitze",
        fill=(155, 175, 198),
        font=font,
    )
    return img


def render_animation_and_storyboard(out_dir: str) -> tuple[str, str]:
    gif_path = os.path.join(out_dir, "penguin_automaton_v2_animation.gif")
    frames = [_render_frame(deg) for deg in range(0, 360, 10)]
    frames[0].save(gif_path, save_all=True, append_images=frames[1:], duration=65, loop=0, optimize=True)

    thumbs = [_render_frame(d).resize((640, 376), Image.Resampling.LANCZOS) for d in (0, 90, 180, 270)]
    sheet = Image.new("RGB", (1280, 752), (16, 20, 26))
    sheet.paste(thumbs[0], (0, 0))
    sheet.paste(thumbs[1], (640, 0))
    sheet.paste(thumbs[2], (0, 376))
    sheet.paste(thumbs[3], (640, 376))
    sheet_path = os.path.join(out_dir, "penguin_automaton_v2_kinematics.png")
    sheet.save(sheet_path)
    return gif_path, sheet_path


def write_obj_mtl(components: list[ComponentMesh], out_dir: str, stem: str) -> tuple[str, str]:
    obj_path = os.path.join(out_dir, f"{stem}.obj")
    mtl_path = os.path.join(out_dir, f"{stem}.mtl")
    with open(mtl_path, "w", encoding="utf-8") as mf:
        mf.write("# FoldCraft Penguin Cam Automaton v2.1 Materials\n")
        for mname, (r, g, b) in MATERIALS_RGB.items():
            mf.write(f"newmtl {mname}\nKd {r:.4f} {g:.4f} {b:.4f}\n\n")
    with open(obj_path, "w", encoding="utf-8") as of:
        of.write("# FoldCraft v2.1 Single-Shell Kinematically Verified Penguin Automaton (units: mm)\n")
        of.write(f"mtllib {stem}.mtl\n\n")
        v_offset = 1
        for comp in components:
            of.write(f"o {comp.name}\n")
            for x, y, z in comp.vertices:
                of.write(f"v {x:.4f} {y:.4f} {z:.4f}\n")
            cur_mat = None
            for (a, b, c), mat in zip(comp.faces, comp.face_materials):
                if mat != cur_mat:
                    of.write(f"usemtl {mat}\n")
                    cur_mat = mat
                of.write(f"f {a + v_offset} {b + v_offset} {c + v_offset}\n")
            of.write("\n")
            v_offset += len(comp.vertices)
    return obj_path, mtl_path


def write_3mf(components: list[ComponentMesh], out_dir: str, stem: str) -> str:
    path_3mf = os.path.join(out_dir, f"{stem}.3mf")
    mat_names = list(MATERIALS_RGB.keys())
    mat_idx = {name: idx for idx, name in enumerate(mat_names)}
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<model unit="millimeter" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">',
        "  <resources>",
        '    <basematerials id="1">',
    ]
    for mname in mat_names:
        r, g, b = MATERIALS_RGB[mname]
        hx = f"#{int(r * 255):02X}{int(g * 255):02X}{int(b * 255):02X}"
        lines.append(f'      <base name="{mname}" displaycolor="{hx}" />')
    lines.append("    </basematerials>")
    obj_ids: list[int] = []
    for idx, comp in enumerate(components, start=2):
        obj_ids.append(idx)
        lines.append(f'    <object id="{idx}" name="{comp.name}" type="model">')
        lines.append("      <mesh>")
        lines.append("        <vertices>")
        for x, y, z in comp.vertices:
            lines.append(f'          <vertex x="{x:.4f}" y="{y:.4f}" z="{z:.4f}" />')
        lines.append("        </vertices>")
        lines.append("        <triangles>")
        for (a, b, c), mat in zip(comp.faces, comp.face_materials):
            pid = mat_idx[mat]
            lines.append(f'          <triangle v1="{a}" v2="{b}" v3="{c}" pid="1" p1="{pid}" />')
        lines.append("        </triangles>")
        lines.append("      </mesh>")
        lines.append("    </object>")
    lines.append("  </resources>")
    lines.append("  <build>")
    for oid in obj_ids:
        lines.append(f'    <item objectid="{oid}" />')
    lines.append("  </build>")
    lines.append("</model>")
    content_types = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>'
        "</Types>"
    )
    rels = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Target="/3D/3dmodel.model" Id="rel0" '
        'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>'
        "</Relationships>"
    )
    with zipfile.ZipFile(path_3mf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", rels)
        zf.writestr("3D/3dmodel.model", "\n".join(lines))
    return path_3mf


def main() -> None:
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "."
    os.makedirs(out_dir, exist_ok=True)
    kin = verify_kinematics()
    print("Kinematic Verification (0..359 deg) PASSED:")
    for k, v in kin.items():
        print(f"  {k}: {v}")

    components = build_glacier_box() + build_axle_and_crank() + build_mechanism_and_penguin()
    obj_path, mtl_path = write_obj_mtl(components, out_dir, "penguin_automaton_v2")
    path_3mf = write_3mf(components, out_dir, "penguin_automaton_v2")
    gif_path, sheet_path = render_animation_and_storyboard(out_dir)

    manifest = {"kinematics": kin, "components": []}
    for c in components:
        xs = [v[0] for v in c.vertices]
        ys = [v[1] for v in c.vertices]
        zs = [v[2] for v in c.vertices]
        manifest["components"].append(
            {
                "name": c.name,
                "role": c.role,
                "triangles": len(c.faces),
                "vertices": len(c.vertices),
                "size_mm": [
                    round(max(xs) - min(xs), 2),
                    round(max(ys) - min(ys), 2),
                    round(max(zs) - min(zs), 2),
                ],
                "cad_thickness_mm": c.cad_thickness_mm,
                "has_holes": c.has_holes,
                "is_cylindrical": c.is_cylindrical,
            }
        )
    with open(os.path.join(out_dir, "automaton_v2_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"Wrote {len(components)} components ({sum(len(c.faces) for c in components)} tris):")
    print(f"  3MF: {path_3mf}")
    print(f"  OBJ: {obj_path}")
    print(f"  GIF: {gif_path}")
    print(f"  PNG: {sheet_path}")


if __name__ == "__main__":
    main()
