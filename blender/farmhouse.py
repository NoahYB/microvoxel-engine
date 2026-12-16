"""Build and bake a run-down one-story old Pennsylvania fieldstone farmhouse.

Usage:
  blender -b --factory-startup -P blender/farmhouse.py -- game/assets/farmhouse blender/assets out/farmhouse

Coordinate mapping (local to HOUSE_ORIGIN = (-8.5, 0.25, -16.3) in Bevy):
  Blender +X -> Bevy +X (East, toward farm track & gate)
  Blender -Y -> Bevy +Z (South, front porch facing yard, garden & great oak)
  Blender +Y -> Bevy -Z (North, sunny back meadow)
  Blender +Z -> Bevy +Y (Up; Z=0 is front-yard ground level y=0.25)

Writes:
  <glb_dir>/farmhouse.glb
  <blend_dir>/farmhouse.blend
  <out_dir>/farmhouse_exterior.png
  <out_dir>/farmhouse_interior.png
"""
import math
import os
import random
import sys

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector, noise

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
GLB_DIR = os.path.abspath(argv[0] if len(argv) > 0 else "game/assets/farmhouse")
BLEND_DIR = os.path.abspath(argv[1] if len(argv) > 1 else "blender/assets")
OUT_DIR = os.path.abspath(argv[2] if len(argv) > 2 else "out/farmhouse")
for d in (GLB_DIR, BLEND_DIR, OUT_DIR):
    os.makedirs(d, exist_ok=True)

TEX_SIZE = int(os.environ.get("HOUSE_TEX", 2048))
BAKE_SAMPLES = int(os.environ.get("HOUSE_BAKE_SAMPLES", 12))
RENDER_SAMPLES = int(os.environ.get("HOUSE_RENDER_SAMPLES", 48))

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
rng = random.Random(1787)
TAU = math.tau

# ---------------------------------------------------------------------------
# Architectural constants (shared 1:1 with game/src/house.rs)
# ---------------------------------------------------------------------------
HX = 7.00          # half-length East-West (14.0 m long)
HY = 4.30          # half-depth North-South (8.6 m wide)
WALL_T = 0.48      # thick Pennsylvania fieldstone walls
IX = HX - WALL_T   # 6.52 m interior half-length (13.04 m clear!)
IY = HY - WALL_T   # 3.82 m interior half-width (7.64 m clear!)

Z_FOOT = -0.85     # buried foundation base
Z_PORCH = 0.26     # front porch deck top
Z_FLOOR = 0.34     # interior wide-plank oak floor top
Z_EAVE = 3.30      # main wall top (2.96 m clear ceiling at eaves)
Z_RIDGE = 5.35     # main roof ridge (5.01 m vaulted ceiling!)

PORCH_X = 6.60     # porch spans [-6.60, +6.60]
PORCH_Y0 = -HY     # attaches to South wall at Y = -4.30 (Bevy lz = +4.30)
PORCH_Y1 = -6.70   # porch front edge at Y = -6.70 (Bevy lz = +6.70)
Z_PORCH_WALL = 2.94
Z_PORCH_EAVE = 2.30


def roof_z_at(y, x=0.0):
    """Height of main gable roof deck at Y, with a subtle mid-ridge old-age sag."""
    sag = -0.075 * math.cos(math.pi * max(-1.0, min(1.0, x / HX))) ** 2
    t = min(1.2, abs(y) / HY)
    return (Z_RIDGE + sag) - t * (Z_RIDGE - Z_EAVE)


class WallOpening:
    """Rectangular opening in one of the four stone walls."""
    def __init__(self, wall, u0, u1, z0, z1, kind="window", style="whole", label=""):
        self.wall = wall      # 'S' (y=-HY), 'N' (y=+HY), 'E' (x=+HX), 'W' (x=-HX)
        self.u0 = min(u0, u1)
        self.u1 = max(u0, u1)
        self.z0 = z0
        self.z1 = z1
        self.kind = kind      # 'door', 'window', 'vent'
        self.style = style    # 'whole', 'broken', 'boarded', 'open_in', 'open_out'
        self.label = label

    @property
    def width(self):
        return self.u1 - self.u0

    @property
    def height(self):
        return self.z1 - self.z0

    @property
    def uc(self):
        return 0.5 * (self.u0 + self.u1)

    @property
    def zc(self):
        return 0.5 * (self.z0 + self.z1)


# Note: Blender Y = -Bevy lz!
# South wall (Y = -HY, Bevy lz = +4.3): u is X
# North wall (Y = +HY, Bevy lz = -4.3): u is X
# East wall  (X = +HX, Bevy lx = +7.0): u is Y (so Bevy lz in [+0.35,+1.65] -> Y in [-1.65,-0.35])
# West wall  (X = -HX, Bevy lx = -7.0): u is Y
OPENINGS = [
    # South front wall (under porch)
    WallOpening("S", -0.05, 1.35, Z_FLOOR, 2.54, kind="door", style="open_in", label="front_door"),
    WallOpening("S", -5.10, -3.85, 1.05, 2.55, kind="window", style="broken"),
    WallOpening("S", -2.45, -1.20, 1.05, 2.55, kind="window", style="sag"),
    WallOpening("S", 3.35, 4.65, 1.05, 2.55, kind="window", style="whole"),
    # North back wall (sunny meadow side)
    WallOpening("N", -4.80, -3.50, 1.05, 2.55, kind="window", style="boarded"),
    WallOpening("N", -1.10, 0.80, 0.98, 2.58, kind="window", style="double_broken"),
    WallOpening("N", 3.10, 4.45, 1.05, 2.55, kind="window", style="whole"),
    # East gable wall (facing incoming dirt track)
    WallOpening("E", -1.65, -0.35, Z_FLOOR, 2.48, kind="door", style="open_out", label="east_door"),
    WallOpening("E", 1.20, 2.55, 1.05, 2.55, kind="window", style="whole"),
    WallOpening("E", -0.52, 0.52, 3.68, 4.46, kind="vent", style="broken"),
    # West gable wall (flanking the stone fireplace)
    WallOpening("W", -3.15, -2.20, 1.15, 2.40, kind="window", style="broken"),
    WallOpening("W", 2.20, 3.15, 1.15, 2.40, kind="window", style="whole"),
]

# Ragged skylight holes in the North roof slope (+Y in Blender, -lz in Bevy)
ROOF_HOLES = [
    # (x0, x1, y0, y1) in Blender coords
    (1.25, 3.35, 0.85, 2.85),
    (-4.45, -3.15, 1.55, 3.10),
]


def in_roof_hole(x, y):
    for x0, x1, y0, y1 in ROOF_HOLES:
        if x0 <= x <= x1 and y0 <= y <= y1:
            return True
    return False


# ---------------------------------------------------------------------------
# Mesh builder helper with per-vertex attributes (rand, wear, soot)
# ---------------------------------------------------------------------------
class MeshPart:
    def __init__(self, name):
        self.name = name
        self.bm = bmesh.new()
        self.l_rand = self.bm.verts.layers.float.new("rand")
        self.l_wear = self.bm.verts.layers.float.new("wear")
        self.l_soot = self.bm.verts.layers.float.new("soot")

    def box(self, m, size, subdiv=1, jitter=0.0, bulge=0.0, rand_val=None, wear=0.0, soot=0.0):
        """Add an oriented box of full dimensions `size` = (sx, sy, sz)."""
        n0 = len(self.bm.verts)
        res = bmesh.ops.create_cube(self.bm, size=1.0)
        if subdiv > 0:
            edges = list({e for v in res["verts"] for e in v.link_edges})
            bmesh.ops.subdivide_edges(self.bm, edges=edges, cuts=subdiv, use_grid_fill=True)
        self.bm.verts.ensure_lookup_table()
        verts = [self.bm.verts[i] for i in range(n0, len(self.bm.verts))]
        rv = rng.random() if rand_val is None else rand_val
        for v in verts:
            u = v.co.copy()
            local = Vector((u.x * size[0], u.y * size[1], u.z * size[2]))
            if bulge != 0.0:
                flat = sum(1 for c in u if abs(c) < 1e-4)
                if flat:
                    local += Vector((
                        math.copysign(1, u.x) if abs(u.x) > 0.4 else 0.0,
                        math.copysign(1, u.y) if abs(u.y) > 0.4 else 0.0,
                        math.copysign(1, u.z) if abs(u.z) > 0.4 else 0.0,
                    )) * bulge * (1.0 if flat == 2 else 0.5)
            if jitter > 0.0:
                local += Vector((rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1))) * jitter
            v.co = m @ local
            v[self.l_rand] = rv
            v[self.l_wear] = wear
            v[self.l_soot] = soot

    def beam_between(self, p0, p1, w, h, up=Vector((0, 0, 1)), subdiv=0, jitter=0.003, rand_val=None, wear=0.0):
        p0, p1 = Vector(p0), Vector(p1)
        d = p1 - p0
        L = d.length
        if L < 1e-4:
            return
        along = d / L
        side = along.cross(up)
        if side.length < 1e-4:
            side = along.cross(Vector((1, 0, 0)))
        side.normalize()
        up_orth = side.cross(along).normalized()
        rot = Matrix((along, side, up_orth)).transposed().to_4x4()
        m = Matrix.Translation((p0 + p1) * 0.5) @ rot
        self.box(m, (L, w, h), subdiv=subdiv, jitter=jitter, rand_val=rand_val, wear=wear)

    def prism_wall_panel(self, pts_2d, thickness, frame_matrix, rand_val=None, wear=0.0, soot=0.0):
        """Extrude a 2D polygon [(u, z), ...] along local Y by [-thickness/2, +thickness/2]."""
        rv = rng.random() if rand_val is None else rand_val
        front = []
        back = []
        for u, z in pts_2d:
            vf = self.bm.verts.new(frame_matrix @ Vector((u, -thickness * 0.5, z)))
            vb = self.bm.verts.new(frame_matrix @ Vector((u, thickness * 0.5, z)))
            for v in (vf, vb):
                v[self.l_rand] = rv
                v[self.l_wear] = wear
                v[self.l_soot] = soot
            front.append(vf)
            back.append(vb)
        try:
            self.bm.faces.new(front)
            self.bm.faces.new(list(reversed(back)))
            n = len(pts_2d)
            for i in range(n):
                j = (i + 1) % n
                self.bm.faces.new((front[i], back[i], back[j], front[j]))
        except ValueError:
            pass

    def finish(self, bevel_width=0.0, bevel_segments=1, smooth=True):
        bmesh.ops.recalc_face_normals(self.bm, faces=self.bm.faces)
        me = bpy.data.meshes.new(self.name)
        self.bm.to_mesh(me)
        self.bm.free()
        for p in me.polygons:
            p.use_smooth = smooth
        ob = bpy.data.objects.new(self.name, me)
        scene.collection.objects.link(ob)
        if bevel_width > 0.0:
            bev = ob.modifiers.new("bevel", "BEVEL")
            bev.width = bevel_width
            bev.segments = bevel_segments
            bev.limit_method = "ANGLE"
            bev.angle_limit = math.radians(32)
        return ob


# ---------------------------------------------------------------------------
# 1. STONEWORK: Pennsylvania fieldstone walls, mortar core, quoins, hearth, steps
# ---------------------------------------------------------------------------
def wall_transform(wall, u, depth_offset, z):
    """Return 4x4 transform at coordinate `u` along `wall`, `depth_offset` outward from wall center, height `z`.
    Local axes of returned matrix: X = along wall, Y = outward normal, Z = up.
    """
    if wall == "S":
        # Center Y = -HY + WALL_T/2, outward is -Y -> along +X, outward -Y => cross(+X, -Y) = -Z, so use along -X or rotate:
        # Let's build orthogonal basis explicitly: X_axis = along, Y_axis = outward, Z_axis = up (det = +1)
        # If Y_axis = (0, -1, 0) and Z_axis = (0, 0, 1), then X_axis = Y x Z = (-1, 0, 0)? Wait: X x Y = Z => (-1,0,0)x(0,-1,0)=(0,0,1)!
        # Easier: keep X_axis = (+1,0,0) or (0,+1,0), Z_axis = (0,0,1), Y_axis = Z x X so det = +1, and shift along outward!
        yc = -HY + WALL_T * 0.5 - depth_offset
        return Matrix.Translation((u, yc, z))
    if wall == "N":
        yc = HY - WALL_T * 0.5 + depth_offset
        return Matrix.Translation((u, yc, z))
    if wall == "E":
        xc = HX - WALL_T * 0.5 + depth_offset
        return Matrix.Translation((xc, u, z)) @ Matrix.Rotation(math.pi * 0.5, 4, "Z")
    if wall == "W":
        xc = -HX + WALL_T * 0.5 - depth_offset
        return Matrix.Translation((xc, u, z)) @ Matrix.Rotation(math.pi * 0.5, 4, "Z")
    raise ValueError(wall)


def wall_openings(wall):
    return [op for op in OPENINGS if op.wall == wall]


def build_stonework():
    st = MeshPart("house_stone")

    # A. Recessed mortar core for all 4 walls (split around openings so no booleans can glitch!)
    core_t = WALL_T - 0.14
    for wall, u_min, u_max in (("S", -HX + 0.12, HX - 0.12), ("N", -HX + 0.12, HX - 0.12),
                               ("E", -HY + 0.12, HY - 0.12), ("W", -HY + 0.12, HY - 0.12)):
        ops = wall_openings(wall)
        # Slice wall into fine vertical strips (~0.45m) so gable tops follow roof pitch cleanly
        raw_cuts = sorted({u_min, u_max} | {max(u_min, min(u_max, op.u0)) for op in ops} | {max(u_min, min(u_max, op.u1)) for op in ops})
        cuts = [raw_cuts[0]]
        for ca, cb in zip(raw_cuts, raw_cuts[1:]):
            n_sub = max(1, int(math.ceil((cb - ca) / 0.42)))
            for s_i in range(1, n_sub + 1):
                cuts.append(ca + (cb - ca) * s_i / n_sub)
        for ua, ub in zip(cuts, cuts[1:]):
            if ub - ua < 0.02:
                continue
            uc = 0.5 * (ua + ub)
            # Determine top of masonry core at this strip (use outer corner so nothing pokes above roof!)
            if wall in ("S", "N"):
                z_top = Z_EAVE - 0.04
            elif wall == "W":
                u_outer = max(abs(ua), abs(ub))
                z_top = roof_z_at(u_outer, -HX) - 0.10
            else:
                z_top = Z_EAVE + 0.02
            blocking = [op for op in ops if op.u0 < uc < op.u1 and op.z0 < z_top]
            z_cuts = sorted({Z_FOOT, z_top} | {max(Z_FOOT, min(z_top, op.z0)) for op in blocking} | {max(Z_FOOT, min(z_top, op.z1)) for op in blocking})
            for za, zb in zip(z_cuts, z_cuts[1:]):
                if zb - za < 0.02:
                    continue
                zc = 0.5 * (za + zb)
                if any(op.u0 < uc < op.u1 and op.z0 < zc < op.z1 for op in blocking):
                    continue
                m = wall_transform(wall, uc, 0.0, zc)
                st.box(m, (ub - ua, core_t, zb - za), subdiv=1, jitter=0.008, rand_val=0.45, wear=0.55)

    # B. Coursed Pennsylvania fieldstone blocks on exterior & interior faces
    courses = []
    z = Z_FOOT
    while z < Z_RIDGE + 0.2:
        ch = rng.uniform(0.18, 0.31)
        courses.append((z, z + ch))
        z += ch

    gap = 0.026
    for wall, u_min, u_max in (("S", -HX + 0.26, HX - 0.26), ("N", -HX + 0.26, HX - 0.26),
                               ("E", -HY + 0.26, HY - 0.26), ("W", -HY + 0.26, HY - 0.26)):
        ops = wall_openings(wall)
        for face_sign in (1.0, -1.0):  # +1 = exterior, -1 = interior
            for za, zb in courses:
                zc = 0.5 * (za + zb)
                if wall in ("S", "N") and zb > Z_EAVE + 0.04:
                    continue
                if wall == "E" and zb > Z_EAVE + 0.05:
                    continue
                u = u_min
                while u < u_max - 0.08:
                    w = min(rng.uniform(0.28, 0.68), u_max - u)
                    ua, ub = u, u + w
                    u = ub
                    uc = 0.5 * (ua + ub)
                    if wall == "W" and zb > roof_z_at(max(abs(ua), abs(ub)), -HX) - 0.04:
                        continue
                    # Skip stones inside window/door openings (+ margin for jambs/lintels)
                    hit_op = False
                    for op in ops:
                        pad_u = 0.16 if op.kind != "vent" else 0.10
                        pad_top = 0.22 if op.kind != "vent" else 0.14
                        pad_bot = 0.14 if op.kind == "window" else 0.02
                        if ub > op.u0 - pad_u and ua < op.u1 + pad_u and zb > op.z0 - pad_bot and za < op.z1 + pad_top:
                            hit_op = True
                            break
                    if hit_op:
                        continue
                    # Northwest exterior corner crumble (a few missing upper stones)
                    if face_sign > 0 and ((wall == "N" and uc < -HX + 1.1 and za > 2.4) or (wall == "W" and uc > HY - 1.1 and za > 2.5)):
                        if rng.random() < 0.38:
                            continue
                    depth = rng.uniform(0.17, 0.24)
                    proud = rng.uniform(-0.004, 0.016)
                    offset = face_sign * (WALL_T * 0.5 - depth * 0.5 + proud)
                    low_moss = max(0.0, 1.0 - (za - 0.05) / 0.85)
                    north_moss = 0.16 if (wall == "N" and face_sign > 0) else 0.04
                    wear = min(1.0, 0.15 * rng.random() + 0.35 * low_moss + north_moss) if face_sign > 0 else 0.10 * rng.random()
                    tilt = Euler((rng.uniform(-0.025, 0.025), rng.uniform(-0.025, 0.025), rng.uniform(-0.02, 0.02))).to_matrix().to_4x4()
                    m = wall_transform(wall, uc, offset, zc) @ tilt
                    st.box(m, (w - gap, depth, (zb - za) - gap), subdiv=1, jitter=0.014, bulge=0.014, wear=wear)

    # C. Heavy interlocking dressed corner quoins at all 4 corners
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            z = Z_FOOT
            idx = 0
            while z < Z_EAVE - 0.05:
                h = min(rng.uniform(0.28, 0.38), Z_EAVE - z)
                # NW corner top stone missing/slipped
                if sx < 0 and sy > 0 and z > 2.85:
                    break
                long_x = (idx % 2 == 0)
                lx = 0.56 if long_x else 0.34
                ly = 0.34 if long_x else 0.56
                cx = sx * (HX - lx * 0.5 + 0.02)
                cy = sy * (HY - ly * 0.5 + 0.02)
                wear = min(1.0, 0.5 * max(0.0, 1.0 - z / 1.2) + 0.2 * rng.random())
                m = Matrix.Translation((cx, cy, z + h * 0.5))
                st.box(m, (lx - 0.015, ly - 0.015, h - 0.02), subdiv=1, jitter=0.010, bulge=0.012, wear=wear)
                z += h
                idx += 1

    # D. Dressed stone sills, jamb quoins, and flat-arch voussoir lintels around every opening
    for op in OPENINGS:
        # Stone voussoir arch / heavy stone lintel
        n_v = 7 if op.width > 1.5 else 5
        span = op.width + 0.34
        vw = span / n_v
        lh = 0.24 if op.kind != "vent" else 0.16
        for k in range(n_v):
            u = op.u0 - 0.17 + (k + 0.5) * vw
            keystone_lift = 0.03 if k == n_v // 2 else 0.0
            lean = (k - n_v // 2) * 0.035
            m = wall_transform(op.wall, u, 0.0, op.z1 + lh * 0.5 + keystone_lift * 0.5) @ Matrix.Rotation(lean, 4, "Y")
            st.box(m, (vw - 0.018, WALL_T + 0.05, lh + keystone_lift), subdiv=1, jitter=0.008, bulge=0.010, wear=0.25)
        # Jamb dressed stones
        for side in (-1.0, 1.0):
            z = op.z0
            j = 0
            while z < op.z1 - 0.03:
                jh = min(rng.uniform(0.27, 0.36), op.z1 - z)
                jw = 0.18 if (j % 2 == 0) else 0.13
                u = op.u0 - jw * 0.5 if side < 0 else op.u1 + jw * 0.5
                m = wall_transform(op.wall, u, 0.0, z + jh * 0.5)
                st.box(m, (jw - 0.012, WALL_T + 0.03, jh - 0.018), subdiv=1, jitter=0.008, bulge=0.01, wear=0.2)
                z += jh
                j += 1
        # Projecting weathered stone sill (for windows) or worn stone threshold (for doors)
        if op.kind in ("window", "vent"):
            m = wall_transform(op.wall, op.uc, 0.04, op.z0 - 0.065)
            st.box(m, (op.width + 0.32, WALL_T + 0.14, 0.13), subdiv=1, jitter=0.007, bulge=0.008, wear=0.65)
        elif op.kind == "door":
            m = wall_transform(op.wall, op.uc, 0.02, op.z0 - 0.05)
            st.box(m, (op.width + 0.24, WALL_T + 0.10, 0.11), subdiv=1, jitter=0.006, wear=0.45)

    # E. Great Pennsylvania Walk-In Stone Fireplace & Exterior/Gable Chimney (West wall, X = -HX)
    # Raised flagstone hearth apron inside (-6.52..-5.00, Y in [-1.80, +1.80])
    apron_stones = [
        (-6.15, -1.25, 0.72, 1.05), (-6.15, -0.05, 0.72, 1.28), (-6.15, 1.22, 0.72, 1.12),
        (-5.42, -1.18, 0.70, 1.18), (-5.42, 0.08, 0.70, 1.26), (-5.42, 1.28, 0.70, 1.02),
    ]
    for cx, cy, sx, sy in apron_stones:
        st.box(Matrix.Translation((cx, cy, Z_FLOOR + 0.035)), (sx, sy, 0.08), subdiv=1, jitter=0.006, soot=0.25)

    # Fireplace stone cheeks (Y in [-1.58, -0.95] and [+0.95, +1.58], X in [-6.55, -5.52], Z in [Z_FLOOR, 1.88])
    for sy in (-1.0, 1.0):
        z = Z_FLOOR + 0.06
        while z < 1.86:
            ch = min(0.26, 1.88 - z)
            for k, (cx, sx) in enumerate(((-6.22, 0.62), (-5.74, 0.38))):
                cy = sy * (1.26 + (0.03 if k == 0 else -0.02))
                st.box(Matrix.Translation((cx, cy, z + ch * 0.5)), (sx, 0.60, ch - 0.02),
                       subdiv=1, jitter=0.012, bulge=0.012, soot=0.35 if k == 1 else 0.12)
            z += ch
    # Soot-darkened stone fireback
    st.box(Matrix.Translation((-6.44, 0.0, 1.15)), (0.22, 1.92, 1.56), subdiv=1, jitter=0.015, soot=0.92)
    # Tapering interior stone chimney hood above mantel (Z = 2.08 up to roof Z = 4.95)
    z = 2.08
    while z < 5.05:
        t = (z - 2.08) / 3.0
        ch = 0.28
        half_y = 1.52 - 0.62 * t
        front_x = -5.56 - 0.42 * t
        cx = 0.5 * (-6.54 + front_x)
        sx = front_x - (-6.54)
        n_b = max(3, int(round(2 * half_y / 0.48)))
        bw = (2 * half_y) / n_b
        for i in range(n_b):
            cy = -half_y + (i + 0.5) * bw
            st.box(Matrix.Translation((cx, cy, z + ch * 0.5)), (sx, bw - 0.022, ch - 0.022),
                   subdiv=1, jitter=0.014, bulge=0.014, soot=0.08 * (1.0 - t))
        z += ch

    # Exterior projecting stone chimney back & stack rising through roof ridge to Z = 6.45
    z = Z_FOOT
    while z < 6.42:
        ch = 0.27
        t = max(0.0, (z - 2.2) / 4.2)
        half_y = 1.18 - 0.38 * t
        x_out = -7.58 + 0.22 * t
        x_in = -6.32 if z > 4.6 else -6.96
        cx = 0.5 * (x_out + x_in)
        sx = x_in - x_out
        n_b = max(2, int(round(2 * half_y / 0.44)))
        bw = (2 * half_y) / n_b
        for i in range(n_b):
            cy = -half_y + (i + 0.5) * bw
            wear = min(1.0, 0.45 * max(0.0, 1.0 - z / 1.3) + 0.35 * max(0.0, (z - 5.2) / 1.2) + 0.15 * rng.random())
            st.box(Matrix.Translation((cx, cy, z + ch * 0.5)), (sx, bw - 0.02, ch - 0.02),
                   subdiv=1, jitter=0.014, bulge=0.014, wear=wear, soot=0.35 * max(0.0, (z - 5.6) / 0.9))
        z += ch
    # Chimney stone cap & dark flue collar
    st.box(Matrix.Translation((-6.84, 0.0, 6.48)), (1.16, 1.72, 0.13), subdiv=1, jitter=0.008, wear=0.55, soot=0.55)
    st.box(Matrix.Translation((-6.84, 0.0, 6.62)), (0.64, 0.96, 0.18), subdiv=1, jitter=0.008, soot=0.88)

    # F. Front porch fieldstone piers & wide stone steps (South & East doors)
    for px in (-6.35, -3.90, -0.65, 1.95, 4.30, 6.35):
        st.box(Matrix.Translation((px, PORCH_Y1 + 0.22, -0.32)), (0.52, 0.52, 1.06),
               subdiv=1, jitter=0.015, bulge=0.015, wear=0.65)
    for px in (-6.35, 6.35):
        st.box(Matrix.Translation((px, -5.45, -0.32)), (0.48, 0.56, 1.06),
               subdiv=1, jitter=0.015, wear=0.55)

    # Wide front porch steps (aligned with front door X in [-0.50, +1.70], Y from -6.70 out to -7.48)
    for sx_off, sw in ((-0.02, 1.08), (1.10, 1.10)):
        st.box(Matrix.Translation((sx_off, -7.08, -0.18)), (sw, 0.80, 0.62),
               subdiv=1, jitter=0.010, bulge=0.010, wear=0.62)

    # East track-side stone steps (aligned with east door Y in [-1.65, -0.35], X from +7.00 out to +8.10)
    st.box(Matrix.Translation((7.32, -1.00, -0.20)), (0.68, 1.56, 0.80), subdiv=1, jitter=0.010, wear=0.55)
    st.box(Matrix.Translation((7.82, -1.00, -0.32)), (0.62, 1.44, 0.76), subdiv=1, jitter=0.010, wear=0.68)

    # G. Fallen mossy fieldstones in the weeds by the crumbled Northwest corner
    for _ in range(16):
        fx = -HX - rng.uniform(0.15, 1.35) if rng.random() < 0.5 else -HX + rng.uniform(-0.4, 1.4)
        fy = HY + rng.uniform(0.15, 1.25)
        sz = (rng.uniform(0.24, 0.46), rng.uniform(0.18, 0.34), rng.uniform(0.15, 0.25))
        m = Matrix.Translation((fx, fy, -0.12 + sz[2] * 0.35)) @ Euler(
            (rng.uniform(-0.35, 0.35), rng.uniform(-0.35, 0.35), rng.uniform(0, TAU))
        ).to_matrix().to_4x4()
        st.box(m, sz, subdiv=1, jitter=0.018, bulge=0.016, wear=rng.uniform(0.55, 0.95))

    return st.finish(bevel_width=0.022, bevel_segments=1, smooth=True)


# ---------------------------------------------------------------------------
# 2. WOODWORK: Wide-plank oak floor, vaulted trusses, rafters, porch deck, hearth mantel
# ---------------------------------------------------------------------------
def build_woodwork():
    wd = MeshPart("house_wood")

    # Subfloor dark slab under the planks so no light leaks between floorboard cracks
    wd.box(Matrix.Translation((0.0, 0.0, Z_FLOOR - 0.16)), (2 * IX + 0.2, 2 * IY + 0.2, 0.26),
           subdiv=0, rand_val=0.12, wear=0.8)

    # A. Interior wide-plank aged oak floorboards (running East-West along X)
    y = -IY - 0.02
    row_i = 0
    while y < IY + 0.02:
        pw = rng.uniform(0.22, 0.31)
        yc = y + pw * 0.5
        y += pw
        x = -IX - 0.04
        if row_i % 2 == 1:
            first_len = rng.uniform(1.6, 3.2)
            xc = x + first_len * 0.5
            wd.box(Matrix.Translation((xc, yc, Z_FLOOR - 0.018)), (first_len - 0.006, pw - 0.005, 0.036),
                   subdiv=0, jitter=0.001, wear=0.35)
            x += first_len
        while x < IX + 0.04:
            plen = min(rng.uniform(2.6, 4.8), (IX + 0.04) - x)
            if plen < 0.25:
                break
            xc = x + plen * 0.5
            # Skip plank height inside the raised stone hearth apron so stones stand proud
            warp = rng.uniform(-0.0025, 0.0025)
            roll = rng.uniform(-0.008, 0.008)
            traffic = math.exp(-((xc - 0.8) ** 2 / 18.0 + (yc + 0.5) ** 2 / 9.0))
            m = Matrix.Translation((xc, yc, Z_FLOOR - 0.018 + warp)) @ Matrix.Rotation(roll, 4, "X")
            wd.box(m, (plen - 0.006, pw - 0.005, 0.036), subdiv=0, jitter=0.001, wear=0.25 + 0.45 * traffic)
            x += plen
        row_i += 1

    # B. Vaulted Open Timber Roof Framing: Wall plates, Ridge beam, 4 King-Post Trusses, Rafters & Lath
    for sy in (-1.0, 1.0):
        wd.beam_between((-HX - 0.35, sy * (HY - 0.22), Z_EAVE - 0.02),
                        (HX + 0.35, sy * (HY - 0.22), Z_EAVE - 0.02), 0.22, 0.18, wear=0.45)
    # Sagging ridge beam
    n_seg = 8
    for i in range(n_seg):
        xa = -HX - 0.42 + (2 * HX + 0.84) * i / n_seg
        xb = -HX - 0.42 + (2 * HX + 0.84) * (i + 1) / n_seg
        wd.beam_between((xa, 0.0, roof_z_at(0.0, xa) - 0.10),
                        (xb, 0.0, roof_z_at(0.0, xb) - 0.10), 0.16, 0.22, wear=0.5)

    # 4 open hand-hewn oak king-post trusses (keeping the full 13m x 7.6m room open below Z=3.26!)
    for tx in (-4.15, -1.35, 1.55, 4.35):
        rz = roof_z_at(0.0, tx) - 0.14
        # Heavy tie-beam spanning North-South at eave level
        wd.beam_between((tx, -IY - 0.15, Z_EAVE - 0.02), (tx, IY + 0.15, Z_EAVE - 0.02), 0.22, 0.24, wear=0.55)
        # Central king post
        wd.beam_between((tx, 0.0, Z_EAVE + 0.08), (tx, 0.0, rz), 0.18, 0.18, up=Vector((1, 0, 0)), wear=0.5)
        # Principal rafters & diagonal braces
        for sy in (-1.0, 1.0):
            wd.beam_between((tx, 0.0, rz), (tx, sy * (HY + 0.38), roof_z_at(HY + 0.38, tx) - 0.08), 0.16, 0.18, wear=0.5)
            wd.beam_between((tx, 0.0, Z_EAVE + 0.22), (tx, sy * 2.05, roof_z_at(2.05, tx) - 0.12), 0.13, 0.14, wear=0.45)

    # Common rafters every ~0.95 m
    n_raf = 16
    for i in range(n_raf):
        rx = -HX - 0.32 + (2 * HX + 0.64) * i / (n_raf - 1)
        for sy in (-1.0, 1.0):
            wd.beam_between((rx, 0.0, roof_z_at(0.0, rx) - 0.07),
                            (rx, sy * (HY + 0.45), roof_z_at(HY + 0.45, rx) - 0.07),
                            0.10, 0.13, wear=0.5)

    # Roof deck lath boards (seen from inside looking up! Broken cleanly around the two skylight holes)
    for sy in (-1.0, 1.0):
        n_b = 18
        for k in range(n_b):
            ya = sy * (0.08 + (HY + 0.36) * k / n_b)
            yb = sy * (0.08 + (HY + 0.36) * (k + 1) / n_b)
            yc = 0.5 * (ya + yb)
            # Slice along X around roof holes (stopping neatly inside the gable rake bargeboards)
            xs = [-HX - 0.34, HX + 0.34]
            if sy > 0:
                for hx0, hx1, hy0, hy1 in ROOF_HOLES:
                    if hy0 - 0.05 <= yc <= hy1 + 0.05:
                        xs.extend([hx0 + rng.uniform(-0.14, 0.12), hx1 + rng.uniform(-0.12, 0.14)])
            xs = sorted(xs)
            for xa, xb in zip(xs, xs[1:]):
                xc = 0.5 * (xa + xb)
                if sy > 0 and in_roof_hole(xc, yc):
                    continue
                if xb - xa < 0.20:
                    continue
                za = roof_z_at(abs(yc), xa) - 0.02
                zb = roof_z_at(abs(yc), xb) - 0.02
                slope_ang = math.atan2(Z_RIDGE - Z_EAVE, HY) * (-sy)
                up_n = Vector((0.0, -math.sin(slope_ang), math.cos(slope_ang)))
                wd.beam_between((xa, yc, za), (xb, yc, zb), abs(yb - ya) - 0.012, 0.026, up=up_n, jitter=0.002, wear=0.6)

    # Gable rake / bargeboards along East and West roof overhangs
    for gx in (-HX - 0.38, HX + 0.38):
        for sy in (-1.0, 1.0):
            wd.beam_between((gx, 0.0, roof_z_at(0.0, gx) + 0.01),
                            (gx, sy * (HY + 0.46), roof_z_at(HY + 0.46, gx) + 0.01),
                            0.045, 0.18, up=Vector((1, 0, 0)), wear=0.68)

    # C. East Gable Weathered Clapboards (above Z_EAVE up to ridge on X = +HX, framing the attic vent)
    vent = next(op for op in OPENINGS if op.kind == "vent")
    z = Z_EAVE + 0.04
    while z < Z_RIDGE - 0.08:
        bh = 0.19
        zc = z + bh * 0.5
        half_span = max(0.0, HY * (1.0 - (z - Z_EAVE) / (Z_RIDGE - Z_EAVE)))
        if half_span < 0.18:
            break
        segs = [(-half_span, half_span)]
        if vent.z0 - 0.06 < zc < vent.z1 + 0.06:
            segs = [(-half_span, max(-half_span, vent.u0 - 0.06)), (min(half_span, vent.u1 + 0.06), half_span)]
        for ya, yb in segs:
            if yb - ya < 0.12:
                continue
            yc = 0.5 * (ya + yb)
            m = Matrix.Translation((HX - 0.14, yc, zc)) @ Matrix.Rotation(0.08, 4, "Y")
            wd.box(m, (0.04, yb - ya, bh + 0.02), subdiv=0, jitter=0.002, wear=0.72)
            # Interior backing board
            wd.box(Matrix.Translation((HX - 0.30, yc, zc)), (0.03, yb - ya, bh), subdiv=0, wear=0.55)
        z += bh

    # D. Front Porch Deck, Ledger, Header Beam & Porch Rafters (Y in [-6.70, -4.30])
    # Porch Rim & Joist Ledger
    wd.box(Matrix.Translation((0.0, -5.50, Z_PORCH - 0.14)), (2 * PORCH_X - 0.1, 2.28, 0.20), subdiv=0, wear=0.8)
    # Individual weathered grey porch boards running North-South (Y direction)
    px = -PORCH_X
    while px < PORCH_X - 0.04:
        bw = min(rng.uniform(0.16, 0.23), PORCH_X - px)
        xc = px + bw * 0.5
        px += bw
        short = rng.uniform(0.08, 0.25) if (xc < -5.2 and rng.random() < 0.25) else 0.0
        warp = rng.uniform(-0.004, 0.004)
        yc = 0.5 * (PORCH_Y0 + (PORCH_Y1 + short))
        blen = abs((PORCH_Y1 + short) - PORCH_Y0)
        wd.box(Matrix.Translation((xc, yc, Z_PORCH - 0.018 + warp)), (bw - 0.008, blen, 0.036),
               subdiv=0, jitter=0.0015, wear=0.78)

    # Porch header beam (with a gentle sag around X = -3.9 where the leaning post stands)
    def porch_eave_z(x):
        return Z_PORCH_EAVE - 0.08 * math.exp(-((x + 3.8) / 1.9) ** 2)

    n_pseg = 10
    for i in range(n_pseg):
        xa = -PORCH_X + 2 * PORCH_X * i / n_pseg
        xb = -PORCH_X + 2 * PORCH_X * (i + 1) / n_pseg
        wd.beam_between((xa, PORCH_Y1 + 0.16, porch_eave_z(xa) - 0.06),
                        (xb, PORCH_Y1 + 0.16, porch_eave_z(xb) - 0.06), 0.16, 0.18, wear=0.72)

    # Porch rafters & deck slats
    for i in range(15):
        rx = -PORCH_X + 0.12 + (2 * PORCH_X - 0.24) * i / 14
        wd.beam_between((rx, PORCH_Y0 + 0.05, Z_PORCH_WALL - 0.05),
                        (rx, PORCH_Y1 - 0.12, porch_eave_z(rx) - 0.02), 0.08, 0.11, wear=0.68)
    for k in range(8):
        f = (k + 0.5) / 8
        yy = PORCH_Y0 + (PORCH_Y1 - 0.12 - PORCH_Y0) * f
        for i in range(6):
            xa = -PORCH_X - 0.10 + (2 * PORCH_X + 0.20) * i / 6
            xb = -PORCH_X - 0.10 + (2 * PORCH_X + 0.20) * (i + 1) / 6
            za = Z_PORCH_WALL + (porch_eave_z(xa) - Z_PORCH_WALL) * f + 0.03
            zb = Z_PORCH_WALL + (porch_eave_z(xb) - Z_PORCH_WALL) * f + 0.03
            wd.beam_between((xa, yy, za), (xb, yy, zb), 0.24, 0.022, wear=0.65)

    # E. Heavy Hand-Hewn Oak Fireplace Mantel Beam + Charred Logs inside the Hearth
    wd.box(Matrix.Translation((-5.52, 0.0, 1.96)), (0.34, 3.36, 0.22), subdiv=1, jitter=0.008, bulge=0.006, wear=0.65)
    # Two charred logs on simple iron/dark wood dogs in the firebox
    for ly_off, ang in ((-0.22, 0.12), (0.18, -0.15)):
        m = Matrix.Translation((-6.05, ly_off, Z_FLOOR + 0.16)) @ Euler((ang, 0.05, 0.08)).to_matrix().to_4x4()
        wd.box(m, (0.20, 1.15, 0.18), subdiv=1, jitter=0.015, wear=0.9)

    # F. Sparse perimeter touches (keeping the vast hall wide open!)
    # An old weathered pine settle bench tucked by the South-West interior wall
    bx, by = -3.55, -3.36
    wd.box(Matrix.Translation((bx, by, Z_FLOOR + 0.43)), (1.85, 0.44, 0.045), subdiv=0, jitter=0.002, wear=0.55)
    wd.box(Matrix.Translation((bx, by - 0.19, Z_FLOOR + 0.78)), (1.85, 0.04, 0.62), subdiv=0, jitter=0.002, wear=0.55)
    for lx in (-0.78, 0.78):
        for ly in (-0.16, 0.16):
            wd.box(Matrix.Translation((bx + lx, by + ly, Z_FLOOR + 0.21)), (0.06, 0.06, 0.42), subdiv=0, wear=0.6)

    # A couple of loose old boards & crate leaning quietly in the far South-East corner
    wd.box(Matrix.Translation((5.92, -3.32, Z_FLOOR + 0.26)) @ Matrix.Rotation(0.18, 4, "Z"),
           (0.62, 0.48, 0.52), subdiv=0, jitter=0.004, wear=0.7)
    for k, ang in enumerate((-0.24, -0.19)):
        wd.beam_between((6.28 - k * 0.16, -3.55, Z_FLOOR + 0.02),
                        (6.42 - k * 0.12, -3.65, Z_FLOOR + 1.85), 0.18, 0.03,
                        up=Vector((math.cos(ang), math.sin(ang), 0)), wear=0.75)

    return wd.finish(bevel_width=0.006, bevel_segments=1, smooth=False)


# ---------------------------------------------------------------------------
# 3. PLASTER, WINDOWS, DOORS, PORCH POSTS & RAG RUG
# ---------------------------------------------------------------------------
def build_plaster_and_trim():
    pt = MeshPart("house_plaster_trim")

    # A. Exterior & Interior Hand-Troweled White Earth/Lime Plaster
    # Exterior earth-plaster coat wrapping all four walls seamlessly (sliced only at
    # opening boundaries and small spalled patches so there are no grid seams).
    ext_flaked_zones = [
        ("N", -HX, -HX + 1.25, 2.35, 3.35),   # crumbled NW corner
        ("W", HY - 1.25, HY, 2.40, 3.40),     # crumbled NW corner
        ("S", -6.15, -5.30, -0.10, 0.55),     # small low spalled patch on SW porch wall
        ("E", 2.95, 3.75, -0.10, 0.62),       # small low spalled patch on NE corner
    ]
    for wall, u_min, u_max in (
        ("S", -HX - 0.04, HX + 0.04),
        ("N", -HX - 0.04, HX + 0.04),
        ("E", -HY - 0.04, HY + 0.04),
        ("W", -HY - 0.04, HY + 0.04),
    ):
        ops = wall_openings(wall)
        zones = [z for z in ext_flaked_zones if z[0] == wall]
        # Exact cuts along opening & flaked-patch edges so reveals stay crisp with no grid lines
        raw_cuts = sorted(
            {u_min, u_max}
            | {max(u_min, min(u_max, op.u0)) for op in ops}
            | {max(u_min, min(u_max, op.u1)) for op in ops}
            | {max(u_min, min(u_max, z[1])) for z in zones}
            | {max(u_min, min(u_max, z[2])) for z in zones}
            | ({-1.15, 1.15} if wall == "W" else set())
        )
        # Only subdivide West gable strips so the top follows the roof pitch smoothly
        if wall == "W":
            u_cuts = [raw_cuts[0]]
            for ca, cb in zip(raw_cuts, raw_cuts[1:]):
                n_sub = max(1, int(math.ceil((cb - ca) / 0.55)))
                for s_i in range(1, n_sub + 1):
                    u_cuts.append(ca + (cb - ca) * s_i / n_sub)
        else:
            u_cuts = raw_cuts

        for ua, ub in zip(u_cuts, u_cuts[1:]):
            if ub - ua < 0.02:
                continue
            uc = 0.5 * (ua + ub)
            if wall == "W" and abs(uc) < 1.14:
                continue  # exterior stone chimney stack sits here
            if wall in ("S", "N"):
                z_top = Z_EAVE + 0.02
            elif wall == "E":
                z_top = Z_EAVE + 0.04
            else:
                z_top = roof_z_at(max(abs(ua), abs(ub)), -HX) - 0.04
            z_bot = -0.30
            blocking = [op for op in ops if op.u0 < uc < op.u1 and op.z0 < z_top]
            flaking = [z for z in zones if z[1] < uc < z[2] and z[3] < z_top]
            z_cuts = sorted(
                {z_bot, z_top}
                | {max(z_bot, min(z_top, op.z0)) for op in blocking}
                | {max(z_bot, min(z_top, op.z1)) for op in blocking}
                | {max(z_bot, min(z_top, z[3])) for z in flaking}
                | {max(z_bot, min(z_top, z[4])) for z in flaking}
            )
            for za, zb in zip(z_cuts, z_cuts[1:]):
                if zb - za < 0.02:
                    continue
                zc = 0.5 * (za + zb)
                if any(op.u0 < uc < op.u1 and op.z0 < zc < op.z1 for op in blocking):
                    continue
                if any(z[1] < uc < z[2] and z[3] < zc < z[4] for z in flaking):
                    continue
                m = wall_transform(wall, uc, WALL_T * 0.5 + 0.018, zc)
                low_wear = max(0.0, 1.0 - (zc - 0.0) / 0.65)
                pt.box(
                    m,
                    ((ub - ua) + 0.010, 0.044, (zb - za) + 0.010),
                    subdiv=2,
                    jitter=0.0025,
                    rand_val=0.18,
                    wear=min(1.0, 0.12 + 0.35 * low_wear),
                )

    # Interior Limewash / Earth Plaster on South, North, East, and flanking West walls
    # Laid cleanly in front of the interior stonework, with a few small weathered patches
    # so warm stone still peeks through.
    flaked_zones = [
        ("S", -5.8, -4.8, 0.34, 1.25), ("S", 2.0, 2.9, 0.34, 1.00),
        ("N", -6.1, -5.2, 0.34, 1.50), ("N", 4.9, 5.9, 2.10, 3.15),
        ("E", -3.5, -2.4, 0.34, 1.20),
    ]
    for wall, u_min, u_max in (("S", -IX, IX), ("N", -IX, IX), ("E", -IY, IY), ("W", -IY, IY)):
        ops = wall_openings(wall)
        zones = [z for z in flaked_zones if z[0] == wall]
        step_u = 0.45
        nu = int(math.ceil((u_max - u_min) / step_u))
        du = (u_max - u_min) / nu
        nz = 8
        dz = (Z_EAVE - 0.06 - Z_FLOOR) / nz
        for iu in range(nu):
            ua = u_min + iu * du
            ub = ua + du
            uc = 0.5 * (ua + ub)
            if wall == "W" and abs(uc) < 1.58:
                continue  # keep walk-in stone fireplace & chimney hood exposed
            for iz in range(nz):
                za = Z_FLOOR + iz * dz
                zb = za + dz
                zc = 0.5 * (za + zb)
                if any(op.u0 - 0.06 < uc < op.u1 + 0.06 and op.z0 - 0.05 < zc < op.z1 + 0.06 for op in ops):
                    continue
                if any(z0_u <= uc <= z1_u and z0_h <= zc <= z1_h for _, z0_u, z1_u, z0_h, z1_h in zones):
                    continue
                near_flake = any(z0_u - 0.30 <= uc <= z1_u + 0.30 and z0_h - 0.30 <= zc <= z1_h + 0.30
                                 for _, z0_u, z1_u, z0_h, z1_h in zones)
                if near_flake and rng.random() < 0.25:
                    continue
                m = wall_transform(wall, uc, -WALL_T * 0.5 - 0.016, zc)
                pt.box(m, (du + 0.006, 0.040, dz + 0.006), subdiv=1, jitter=0.0025 if near_flake else 0.0015,
                       rand_val=0.15, wear=0.45 if near_flake else 0.15 + 0.25 * max(0.0, 1.0 - (zc - Z_FLOOR) / 0.8))

        # Interior worn painted baseboard along the wall foot (skipping doorways)
        cuts = sorted({u_min, u_max} | {max(u_min, min(u_max, op.u0 - 0.08)) for op in ops if op.kind == "door"}
                      | {max(u_min, min(u_max, op.u1 + 0.08)) for op in ops if op.kind == "door"})
        for ua, ub in zip(cuts, cuts[1:]):
            uc = 0.5 * (ua + ub)
            if any(op.kind == "door" and op.u0 - 0.09 < uc < op.u1 + 0.09 for op in ops):
                continue
            if ub - ua > 0.12:
                m = wall_transform(wall, uc, -WALL_T * 0.5 - 0.025, Z_FLOOR + 0.09)
                pt.box(m, (ub - ua, 0.035, 0.18), subdiv=0, rand_val=0.62, wear=0.55)

    # B. Deep Wooden Window Casings, Splayed Jambs & 6-over-6 Run-Down Sashes
    for op in OPENINGS:
        # Jamb & head wood lining inside the thick stone wall
        ft = 0.045
        for side in (-1.0, 1.0):
            m = wall_transform(op.wall, op.u0 + ft * 0.5 if side < 0 else op.u1 - ft * 0.5, 0.0, op.zc)
            pt.box(m, (ft, WALL_T - 0.04, op.height), subdiv=0, rand_val=0.72, wear=0.45)
        m_top = wall_transform(op.wall, op.uc, 0.0, op.z1 - ft * 0.5)
        pt.box(m_top, (op.width, WALL_T - 0.04, ft), subdiv=0, rand_val=0.72, wear=0.45)

        if op.kind == "window":
            # Interior wood sill board
            pt.box(wall_transform(op.wall, op.uc, -WALL_T * 0.5 + 0.08, op.z0 + 0.02),
                   (op.width + 0.16, 0.22, 0.04), subdiv=0, rand_val=0.70, wear=0.50)

            # Build 1 or 2 sash bays (double mullioned window for Center-North!)
            bays = [(op.u0 + 0.045, op.u1 - 0.045)]
            if op.style == "double_broken":
                mid = op.uc
                pt.box(wall_transform(op.wall, mid, 0.0, op.zc), (0.075, 0.14, op.height - 0.04),
                       subdiv=0, rand_val=0.72, wear=0.5)
                bays = [(op.u0 + 0.045, mid - 0.038), (mid + 0.038, op.u1 - 0.045)]

            for bi, (ba, bb) in enumerate(bays):
                bw = bb - ba
                bc = 0.5 * (ba + bb)
                z_mid = op.zc + (0.04 if op.style != "sag" else -0.05)
                sag_rot = Matrix.Rotation(-0.045 if op.style == "sag" else 0.0, 4, "Y")
                # Upper sash (3x2 panes)
                for sz in (z_mid, op.z1 - 0.055):
                    pt.box(wall_transform(op.wall, bc, 0.03, sz) @ sag_rot, (bw, 0.04, 0.042), subdiv=0, rand_val=0.75, wear=0.5)
                for su in (ba + 0.02, bb - 0.02):
                    pt.box(wall_transform(op.wall, su, 0.03, 0.5 * (z_mid + op.z1 - 0.05)) @ sag_rot,
                           (0.04, 0.04, (op.z1 - 0.05) - z_mid), subdiv=0, rand_val=0.75, wear=0.5)
                # Upper muntin bars
                for k in (1, 2):
                    mu = ba + bw * k / 3.0
                    pt.box(wall_transform(op.wall, mu, 0.03, 0.5 * (z_mid + op.z1 - 0.05)) @ sag_rot,
                           (0.020, 0.024, (op.z1 - 0.05) - z_mid), subdiv=0, rand_val=0.75, wear=0.45)
                pt.box(wall_transform(op.wall, bc, 0.03, 0.5 * (z_mid + op.z1 - 0.05)) @ sag_rot,
                       (bw - 0.04, 0.024, 0.020), subdiv=0, rand_val=0.75, wear=0.45)

                # Lower sash: pushed halfway open on 'whole', broken bars on 'broken'/'double_broken'
                low_lift = 0.34 if (op.style == "whole" and bi == 0) else 0.0
                zl0 = op.z0 + 0.045 + low_lift
                zl1 = z_mid + low_lift
                for sz in (zl0, zl1):
                    pt.box(wall_transform(op.wall, bc, -0.03, sz), (bw, 0.04, 0.042), subdiv=0, rand_val=0.74, wear=0.55)
                for su in (ba + 0.02, bb - 0.02):
                    pt.box(wall_transform(op.wall, su, -0.03, 0.5 * (zl0 + zl1)),
                           (0.04, 0.04, zl1 - zl0), subdiv=0, rand_val=0.74, wear=0.55)
                for k in (1, 2):
                    if op.style in ("broken", "double_broken") and k == 2 and bi == 0:
                        continue  # snapped muntin bar!
                    mu = ba + bw * k / 3.0
                    pt.box(wall_transform(op.wall, mu, -0.03, 0.5 * (zl0 + zl1)),
                           (0.020, 0.024, zl1 - zl0), subdiv=0, rand_val=0.74, wear=0.55)
                if op.style not in ("broken",):
                    pt.box(wall_transform(op.wall, bc, -0.03, 0.5 * (zl0 + zl1)),
                           (bw - 0.04, 0.024, 0.020), subdiv=0, rand_val=0.74, wear=0.55)

            # Partially boarded window (two weathered boards nailed askew with sunlight gaps)
            if op.style == "boarded":
                for bz, ang in ((op.z0 + 0.48, 0.14), (op.z0 + 1.02, -0.09)):
                    m = wall_transform(op.wall, op.uc, WALL_T * 0.5 + 0.03, bz) @ Matrix.Rotation(ang, 4, "Y")
                    pt.box(m, (op.width + 0.28, 0.032, 0.21), subdiv=0, jitter=0.002, rand_val=0.52, wear=0.82)

        elif op.kind == "vent":
            # Broken gable louver slats
            for k in range(4):
                if k == 2:
                    continue
                sz = op.z0 + 0.12 + k * 0.17
                m = wall_transform(op.wall, op.uc, 0.0, sz) @ Matrix.Rotation(0.45, 4, "X")
                pt.box(m, (op.width - 0.08, 0.14, 0.022), subdiv=0, rand_val=0.72, wear=0.65)

        elif op.kind == "door":
            # Build an authentic panelled / batten door swung wide open out of the walkway!
            dw = op.width - 0.09
            dh = op.height - 0.05
            if op.style == "open_in":
                # Front door on South wall: hinged on its West jamb (op.u0 + 0.05), swung 102 deg inward (+Y in Blender)
                hinge = Vector((op.u0 + 0.06, -HY + WALL_T - 0.02, op.z0 + 0.02))
                rot = Matrix.Rotation(math.radians(102), 4, "Z")
            else:
                # East door: hinged on its North jamb (op.u1 - 0.06), swung 108 deg outward (+X/+Y)
                hinge = Vector((HX + 0.02, op.u1 - 0.06, op.z0 + 0.02))
                rot = Matrix.Rotation(math.radians(18), 4, "Z")
            # Door frame stiles & rails + recessed panels
            leaf_center = Matrix.Translation(hinge) @ rot @ Matrix.Translation((dw * 0.5, 0.0, dh * 0.5))
            # Stiles
            for sx in (-dw * 0.5 + 0.07, dw * 0.5 - 0.07):
                pt.box(leaf_center @ Matrix.Translation((sx, 0, 0)), (0.14, 0.05, dh), subdiv=0, rand_val=0.88, wear=0.55)
            # Rails
            for rz_off, rh in ((-dh * 0.5 + 0.11, 0.22), (-0.06, 0.16), (dh * 0.5 - 0.09, 0.18)):
                pt.box(leaf_center @ Matrix.Translation((0, 0, rz_off)), (dw - 0.24, 0.05, rh), subdiv=0, rand_val=0.88, wear=0.55)
            # Recessed panels
            pt.box(leaf_center @ Matrix.Translation((0, 0, -dh * 0.27)), (dw - 0.26, 0.024, dh * 0.36), subdiv=0, rand_val=0.86, wear=0.6)
            pt.box(leaf_center @ Matrix.Translation((0, 0, dh * 0.23)), (dw - 0.26, 0.024, dh * 0.38), subdiv=0, rand_val=0.86, wear=0.6)

    # C. Chamfered Front Porch Posts (faded peeling white paint; one leaning askew!)
    post_xs = [(-6.35, 0.0, 0.0), (-3.90, 0.065, -0.03), (-0.65, -0.01, 0.0),
               (1.95, 0.008, 0.0), (4.30, -0.015, 0.01), (6.35, 0.0, 0.0)]
    for px, lean_x, lean_y in post_xs:
        top_z = Z_PORCH_EAVE - 0.08 * math.exp(-((px + 3.8) / 1.9) ** 2) - 0.12
        ph = top_z - Z_PORCH
        pc = Vector((px + lean_x * ph * 0.5, PORCH_Y1 + 0.16 + lean_y * ph * 0.5, Z_PORCH + ph * 0.5))
        rot = Euler((lean_y, -lean_x, 0.0)).to_matrix().to_4x4()
        pt.box(Matrix.Translation(pc) @ rot, (0.14, 0.14, ph), subdiv=0, rand_val=0.76, wear=0.65)
        # Post base & capital collars
        pt.box(Matrix.Translation((px, PORCH_Y1 + 0.16, Z_PORCH + 0.07)), (0.18, 0.18, 0.14), subdiv=0, rand_val=0.76, wear=0.8)
        pt.box(Matrix.Translation((px + lean_x * ph, PORCH_Y1 + 0.16 + lean_y * ph, top_z - 0.06)),
               (0.19, 0.19, 0.12), subdiv=0, rand_val=0.76, wear=0.5)

    # D. Faded Woven Pennsylvania Rag Rug in the open hall (rand_val > 0.93 triggers rug stripe pattern in shader)
    pt.box(Matrix.Translation((-1.85, -0.35, Z_FLOOR + 0.006)), (3.30, 2.35, 0.012),
           subdiv=2, jitter=0.001, rand_val=0.97, wear=0.45)

    return pt.finish(bevel_width=0.005, bevel_segments=1, smooth=False)


# ---------------------------------------------------------------------------
# 4. ROOFING: Standing-seam rusted Pennsylvania tin roof with skylight holes & slipped sheets
# ---------------------------------------------------------------------------
def build_roof():
    rf = MeshPart("house_roof")

    over_x = 0.42
    over_y = 0.46
    pan_w = 0.58
    n_pans = int(round((2 * (HX + over_x)) / pan_w))
    pan_w = (2 * (HX + over_x)) / n_pans

    for sy in (-1.0, 1.0):
        # Slope angle
        slope_ang = math.atan2(Z_RIDGE - Z_EAVE, HY) * (-sy)
        rot_slope = Matrix.Rotation(slope_ang, 4, "X")
        for i in range(n_pans):
            xa = -HX - over_x + i * pan_w
            xb = xa + pan_w
            xc = 0.5 * (xa + xb)
            # Determine Y intervals on this pan (cutting around skylight holes on the +Y North slope,
            # and around the West chimney stack at X < -6.30)
            y_cuts = [0.02, HY + over_y]
            if sy > 0:
                for hx0, hx1, hy0, hy1 in ROOF_HOLES:
                    if xb > hx0 + 0.02 and xa < hx1 - 0.02:
                        y_cuts.extend([max(0.02, hy0), min(HY + over_y, hy1)])
            y_cuts = sorted(set(y_cuts))

            for ya_abs, yb_abs in zip(y_cuts, y_cuts[1:]):
                yc_abs = 0.5 * (ya_abs + yb_abs)
                if sy > 0 and in_roof_hole(xc, yc_abs):
                    continue
                if xc < -6.35 and yc_abs < 1.05:
                    continue  # chimney penetration
                if yb_abs - ya_abs < 0.14:
                    continue

                # Occasional slipped/curled lower tin sheet for run-down character
                slip = 0.0
                tip = 0.0
                if ya_abs > 1.5 and i in (3, 17) and sy < 0:
                    slip = 0.14
                    tip = 0.035
                yc = sy * (yc_abs + slip)
                zc = roof_z_at(yc_abs, xc) + 0.022
                slope_len = (yb_abs - ya_abs) / math.cos(abs(slope_ang))
                m = Matrix.Translation((xc, yc, zc)) @ rot_slope @ Matrix.Rotation(tip, 4, "Y")
                wear = min(1.0, 0.35 + 0.35 * (yc_abs / (HY + over_y)) + (0.2 if sy > 0 else 0.0) + 0.15 * rng.random())
                rf.box(m, (pan_w - 0.014, slope_len, 0.018), subdiv=0, wear=wear)
                # Standing seam rib on pan edge
                m_rib = Matrix.Translation((xb - 0.012, yc, zc + 0.024)) @ rot_slope
                rf.box(m_rib, (0.024, slope_len, 0.042), subdiv=0, wear=min(1.0, wear + 0.18))

    # Ridge cap (broken past chimney)
    for i in range(8):
        xa = -6.25 + (HX + over_x + 6.25) * i / 8
        xb = -6.25 + (HX + over_x + 6.25) * (i + 1) / 8
        xc = 0.5 * (xa + xb)
        rf.box(Matrix.Translation((xc, 0.0, roof_z_at(0.0, xc) + 0.065)),
               ((xb - xa) + 0.01, 0.26, 0.05), subdiv=0, wear=0.65)

    # Porch shed roof corrugated/standing-seam tin (Y from -4.30 out to -6.88)
    p_pans = 22
    pw = (2 * PORCH_X + 0.36) / p_pans
    for i in range(p_pans):
        if i == 5:
            continue  # one missing rusted porch roof sheet near the leaning post!
        xa = -PORCH_X - 0.18 + i * pw
        xb = xa + pw
        xc = 0.5 * (xa + xb)
        eave_z = Z_PORCH_EAVE - 0.08 * math.exp(-((xc + 3.8) / 1.9) ** 2)
        dy = (PORCH_Y1 - 0.18) - PORCH_Y0
        dz = eave_z - Z_PORCH_WALL
        plen = math.hypot(dy, dz)
        pang = -math.atan2(dz, -dy)  # tilts downward toward -Y (flush with porch rafters!)
        yc = PORCH_Y0 + dy * 0.5
        zc = Z_PORCH_WALL + dz * 0.5 + 0.035
        m = Matrix.Translation((xc, yc, zc)) @ Matrix.Rotation(pang, 4, "X")
        rf.box(m, (pw - 0.012, plen, 0.016), subdiv=0, wear=0.55 + 0.3 * rng.random())
        rf.box(Matrix.Translation((xb - 0.01, yc, zc + 0.02)) @ Matrix.Rotation(pang, 4, "X"),
               (0.020, plen, 0.036), subdiv=0, wear=0.75)

    return rf.finish(bevel_width=0.004, bevel_segments=1, smooth=False)


# ---------------------------------------------------------------------------
# Procedural Cycles Shaders (for Texture Baking)
# ---------------------------------------------------------------------------
class NT:
    def __init__(self, mat):
        self.nt = mat.node_tree
        self.nt.nodes.clear()

    def n(self, kind, **props):
        node = self.nt.nodes.new(kind)
        for k, v in props.items():
            setattr(node, k, v)
        return node

    def i(self, kind, inputs=None, **props):
        node = self.n(kind, **props)
        for k, v in (inputs or {}).items():
            node.inputs[k].default_value = v
        return node

    def link(self, a, b):
        self.nt.links.new(a, b)

    def math(self, op, a, b=None, clamp=False):
        m = self.i("ShaderNodeMath", operation=op)
        m.use_clamp = clamp
        for idx, v in enumerate((a, b)):
            if v is None:
                continue
            if isinstance(v, (int, float)):
                m.inputs[idx].default_value = v
            else:
                self.link(v, m.inputs[idx])
        return m.outputs[0]

    def maprange(self, v, a, b, c=0.0, d=1.0, clamp=True):
        if a > b:
            a, b, c, d = b, a, d, c
        m = self.i("ShaderNodeMapRange", {"From Min": a, "From Max": b, "To Min": c, "To Max": d})
        m.clamp = clamp
        m.interpolation_type = "SMOOTHSTEP"
        self.link(v, m.inputs["Value"])
        return m.outputs["Result"]

    def noise(self, vec, scale, detail=4.0, rough=0.55, distortion=0.0, out="Fac"):
        n = self.i("ShaderNodeTexNoise", {"Scale": scale, "Detail": detail, "Roughness": rough, "Distortion": distortion})
        if vec is not None:
            self.link(vec, n.inputs["Vector"])
        return n.outputs[out]

    def ramp(self, v, stops, interp="LINEAR"):
        r = self.n("ShaderNodeValToRGB")
        cr = r.color_ramp
        cr.interpolation = interp
        stops = sorted(stops)
        cr.elements[0].position, cr.elements[0].color = stops[0][0], (*stops[0][1], 1.0)
        cr.elements[1].position, cr.elements[1].color = stops[-1][0], (*stops[-1][1], 1.0)
        for pos, col in stops[1:-1]:
            cr.elements.new(pos).color = (*col, 1.0)
        self.link(v, r.inputs["Fac"])
        return r.outputs["Color"]

    def mix(self, fac, a, b, blend="MIX"):
        m = self.n("ShaderNodeMix", data_type="RGBA", blend_type=blend)
        cols = [s for s in m.inputs if s.type == "RGBA"]
        for sock, v in ((m.inputs[0], fac), (cols[0], a), (cols[1], b)):
            if isinstance(v, (int, float)):
                sock.default_value = v
            elif isinstance(v, tuple):
                sock.default_value = (*v, 1.0)
            else:
                self.link(v, sock)
        return [s for s in m.outputs if s.type == "RGBA"][0]

    def out(self, shader):
        o = self.n("ShaderNodeOutputMaterial")
        self.link(shader, o.inputs["Surface"])


def make_stone_shader():
    """Pennsylvania creek limestone, buff sandstone, ironstone & mossy lime mortar."""
    mat = bpy.data.materials.new("pa_stone_proc")
    t = NT(mat)
    tc = t.n("ShaderNodeTexCoord")
    geo = t.n("ShaderNodeNewGeometry")
    pos = tc.outputs["Object"]
    rand = t.n("ShaderNodeAttribute", attribute_name="rand", attribute_type="GEOMETRY")
    wear = t.n("ShaderNodeAttribute", attribute_name="wear", attribute_type="GEOMETRY")
    soot = t.n("ShaderNodeAttribute", attribute_name="soot", attribute_type="GEOMETRY")

    # Warm limewashed Pennsylvania limestone & pale lime mortar palette
    tones = [
        (0.00, (0.44, 0.42, 0.38)),
        (0.28, (0.56, 0.53, 0.47)),
        (0.45, (0.76, 0.73, 0.67)),  # pale lime mortar core sits at rand=0.45
        (0.62, (0.62, 0.57, 0.49)),
        (0.82, (0.70, 0.65, 0.56)),
        (1.00, (0.52, 0.47, 0.40)),
    ]
    base = t.ramp(rand.outputs["Fac"], tones)
    grain = t.noise(pos, 4.2, detail=7, rough=0.62)
    base = t.mix(t.maprange(grain, 0.25, 0.75), t.mix(1.0, base, (0.86, 0.84, 0.81), "MULTIPLY"),
                 t.mix(1.0, base, (1.10, 1.07, 1.03), "MULTIPLY"))

    # Subtle limewash residue & vertical weathering streaks
    mp = t.n("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (4.5, 4.5, 0.55)
    t.link(pos, mp.inputs["Vector"])
    streak = t.noise(mp.outputs[0], 2.0, detail=3)
    base = t.mix(t.maprange(streak, 0.56, 0.82, 0.0, 0.22), base, (0.48, 0.45, 0.40), "MULTIPLY")

    # Soft AO crevices & understated ground moss
    ao = t.i("ShaderNodeAmbientOcclusion", {"Distance": 0.22}, samples=8)
    crev = t.maprange(ao.outputs["AO"], 0.85, 0.35)
    base = t.mix(t.math("MULTIPLY", crev, 0.28), base, (0.34, 0.32, 0.28))

    up = t.n("ShaderNodeSeparateXYZ")
    t.link(geo.outputs["Normal"], up.inputs[0])
    zsep = t.n("ShaderNodeSeparateXYZ")
    t.link(pos, zsep.inputs[0])
    low = t.maprange(zsep.outputs["Z"], 0.75, -0.1)
    patch = t.noise(pos, 1.1, detail=4, rough=0.6)
    m = t.math("ADD", t.math("MULTIPLY", wear.outputs["Fac"], 0.55), t.math("MULTIPLY", low, 0.40))
    m = t.math("ADD", m, t.math("MULTIPLY", t.maprange(up.outputs["Z"], 0.25, 0.85), 0.35))
    m = t.math("ADD", m, t.math("MULTIPLY", t.math("SUBTRACT", patch, 0.5), 1.1))
    mossmask = t.maprange(m, 0.72, 0.92)
    mosscol = t.ramp(t.noise(pos, 5.5, detail=3), [
        (0.0, (0.14, 0.19, 0.09)), (0.5, (0.22, 0.27, 0.14)), (1.0, (0.32, 0.35, 0.20))
    ])
    col = t.mix(t.math("MULTIPLY", mossmask, 0.55), base, mosscol)
    # Fireplace soot
    col = t.mix(t.maprange(soot.outputs["Fac"], 0.05, 0.95), col, (0.045, 0.042, 0.038))

    bsdf = t.i("ShaderNodeBsdfPrincipled", {"Roughness": 0.91, "Specular IOR Level": 0.28})
    t.link(col, bsdf.inputs["Base Color"])
    pits = t.noise(pos, 16.0, detail=6, rough=0.65)
    h = t.math("ADD", t.math("MULTIPLY", pits, 0.55), t.math("MULTIPLY", grain, 0.45))
    bump = t.i("ShaderNodeBump", {"Strength": 0.35, "Distance": 0.014})
    t.link(h, bump.inputs["Height"])
    t.link(bump.outputs["Normal"], bsdf.inputs["Normal"])
    t.out(bsdf.outputs[0])
    return mat


def make_wood_shader():
    """Aged wide-plank oak, hand-hewn dark rafters, and silvered porch boards."""
    mat = bpy.data.materials.new("pa_wood_proc")
    t = NT(mat)
    tc = t.n("ShaderNodeTexCoord")
    pos = tc.outputs["Object"]
    rand = t.n("ShaderNodeAttribute", attribute_name="rand", attribute_type="GEOMETRY")
    wear = t.n("ShaderNodeAttribute", attribute_name="wear", attribute_type="GEOMETRY")

    # Elongated wood grain stretched along X/Y
    mp = t.n("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (0.7, 5.5, 5.5)
    t.link(pos, mp.inputs["Vector"])
    grain = t.noise(mp.outputs[0], 6.5, detail=6, rough=0.6, distortion=0.35)
    fine = t.noise(mp.outputs[0], 26.0, detail=4, rough=0.65)

    oak = t.ramp(rand.outputs["Fac"], [
        (0.0, (0.14, 0.09, 0.055)),
        (0.45, (0.24, 0.16, 0.095)),
        (0.8, (0.31, 0.21, 0.13)),
        (1.0, (0.20, 0.14, 0.09)),
    ])
    silver = t.ramp(rand.outputs["Fac"], [
        (0.0, (0.22, 0.20, 0.18)),
        (0.5, (0.31, 0.29, 0.26)),
        (1.0, (0.38, 0.35, 0.31)),
    ])
    # Higher wear (>0.68) drifts toward weathered grey-brown porch/clapboard timber
    col = t.mix(t.maprange(wear.outputs["Fac"], 0.62, 0.85), oak, silver)
    col = t.mix(t.maprange(grain, 0.25, 0.75), t.mix(1.0, col, (0.74, 0.71, 0.68), "MULTIPLY"),
                t.mix(1.0, col, (1.18, 1.14, 1.08), "MULTIPLY"))
    col = t.mix(t.maprange(fine, 0.3, 0.7, 0.0, 0.22), col, (0.10, 0.07, 0.05))

    ao = t.i("ShaderNodeAmbientOcclusion", {"Distance": 0.18}, samples=6)
    col = t.mix(t.maprange(ao.outputs["AO"], 0.85, 0.35, 0.0, 0.38), col, (0.06, 0.045, 0.035))

    bsdf = t.i("ShaderNodeBsdfPrincipled", {"Roughness": 0.82, "Specular IOR Level": 0.32})
    t.link(col, bsdf.inputs["Base Color"])
    bump = t.i("ShaderNodeBump", {"Strength": 0.26, "Distance": 0.008})
    t.link(t.math("ADD", t.math("MULTIPLY", grain, 0.6), t.math("MULTIPLY", fine, 0.4)), bump.inputs["Height"])
    t.link(bump.outputs["Normal"], bsdf.inputs["Normal"])
    t.out(bsdf.outputs[0])
    return mat


def make_plaster_trim_shader():
    """Limewashed interior plaster, peeling painted window/door wood, and woven rag rug."""
    mat = bpy.data.materials.new("pa_plaster_trim_proc")
    t = NT(mat)
    tc = t.n("ShaderNodeTexCoord")
    pos = tc.outputs["Object"]
    rand = t.n("ShaderNodeAttribute", attribute_name="rand", attribute_type="GEOMETRY")
    wear = t.n("ShaderNodeAttribute", attribute_name="wear", attribute_type="GEOMETRY")

    # Palette keyed by `rand`:
    #   0.15..0.20 = bright chalk-white / warm earth-lime plaster (interior & exterior)
    #   0.52 = weathered boarding planks
    #   0.62 = dark colonial slate-green/grey baseboard
    #   0.70..0.78 = crisp weathered white window sashes & porch posts
    #   0.86..0.90 = pale weathered sage-cream doors
    #   >0.93 = woven Pennsylvania rag rug stripes!
    paint = t.ramp(rand.outputs["Fac"], [
        (0.10, (0.87, 0.84, 0.78)),
        (0.18, (0.90, 0.88, 0.82)),
        (0.50, (0.34, 0.30, 0.24)),
        (0.62, (0.24, 0.27, 0.25)),
        (0.74, (0.84, 0.82, 0.77)),
        (0.86, (0.76, 0.77, 0.72)),
        (0.92, (0.76, 0.77, 0.72)),
    ], interp="CONSTANT")

    mottle = t.noise(pos, 1.5, detail=5, rough=0.6)
    plaster_grain = t.noise(pos, 18.0, detail=6, rough=0.68)
    peel_n = t.noise(pos, 9.5, detail=5, rough=0.65)
    bare_wood = t.ramp(peel_n, [(0.2, (0.32, 0.27, 0.22)), (0.8, (0.44, 0.38, 0.31))])
    is_wood_trim = t.maprange(rand.outputs["Fac"], 0.55, 0.60)
    peel_mask = t.math("MULTIPLY", is_wood_trim,
                       t.maprange(t.math("ADD", peel_n, t.math("MULTIPLY", wear.outputs["Fac"], 0.28)), 0.82, 0.90))
    col = t.mix(peel_mask, paint, bare_wood)
    # Subtle warm earth-clay & chalk hand-trowel variation on plaster (keeps it bright white)
    col = t.mix(t.maprange(mottle, 0.35, 0.78, 0.0, 0.16), col,
                t.mix(1.0, col, (0.86, 0.82, 0.75), "MULTIPLY"))
    col = t.mix(t.maprange(plaster_grain, 0.30, 0.75, 0.0, 0.08), col,
                t.mix(1.0, col, (0.88, 0.85, 0.80), "MULTIPLY"))
    # Gentle earthy splash right near the ground on exterior plaster
    zsep = t.n("ShaderNodeSeparateXYZ")
    t.link(pos, zsep.inputs[0])
    splash = t.math("MULTIPLY", t.maprange(zsep.outputs["Z"], 0.48, -0.05), t.maprange(mottle, 0.35, 0.72))
    is_plaster = t.maprange(rand.outputs["Fac"], 0.35, 0.25)
    col = t.mix(t.math("MULTIPLY", t.math("MULTIPLY", splash, is_plaster), 0.24), col, (0.58, 0.53, 0.44))

    # Woven rag rug stripes when rand > 0.93
    is_rug = t.maprange(rand.outputs["Fac"], 0.93, 0.95)
    sep = t.n("ShaderNodeSeparateXYZ")
    t.link(pos, sep.inputs[0])
    stripe = t.math("PINGPONG", t.math("MULTIPLY", sep.outputs["X"], 5.5), 1.0)
    weave = t.noise(pos, 42.0, detail=3, rough=0.7)
    rug_col = t.ramp(stripe, [
        (0.0, (0.38, 0.16, 0.12)),
        (0.28, (0.52, 0.45, 0.33)),
        (0.55, (0.17, 0.23, 0.28)),
        (0.80, (0.48, 0.35, 0.18)),
        (1.0, (0.30, 0.15, 0.12)),
    ])
    rug_col = t.mix(t.maprange(weave, 0.2, 0.8, 0.0, 0.35), rug_col, (0.24, 0.21, 0.17))
    col = t.mix(is_rug, col, rug_col)

    ao = t.i("ShaderNodeAmbientOcclusion", {"Distance": 0.20}, samples=6)
    col = t.mix(t.maprange(ao.outputs["AO"], 0.85, 0.35, 0.0, 0.22), col, (0.38, 0.35, 0.31))

    bsdf = t.i("ShaderNodeBsdfPrincipled", {"Roughness": 0.92, "Specular IOR Level": 0.20})
    t.link(col, bsdf.inputs["Base Color"])
    bump = t.i("ShaderNodeBump", {"Strength": 0.26, "Distance": 0.008})
    t.link(
        t.math("ADD", t.math("MULTIPLY", mottle, 0.45),
               t.math("ADD", t.math("MULTIPLY", plaster_grain, 0.35), t.math("MULTIPLY", peel_mask, 0.20))),
        bump.inputs["Height"],
    )
    t.link(bump.outputs["Normal"], bsdf.inputs["Normal"])
    t.out(bsdf.outputs[0])
    return mat


def make_roof_shader():
    """Weathered standing-seam galvanized tin roof with rust runs and lichen."""
    mat = bpy.data.materials.new("pa_roof_proc")
    t = NT(mat)
    tc = t.n("ShaderNodeTexCoord")
    pos = tc.outputs["Object"]
    rand = t.n("ShaderNodeAttribute", attribute_name="rand", attribute_type="GEOMETRY")
    wear = t.n("ShaderNodeAttribute", attribute_name="wear", attribute_type="GEOMETRY")

    zinc = t.ramp(rand.outputs["Fac"], [
        (0.0, (0.24, 0.26, 0.28)),
        (0.5, (0.31, 0.33, 0.34)),
        (1.0, (0.27, 0.28, 0.27)),
    ])
    mp = t.n("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (4.0, 0.8, 1.0)
    t.link(pos, mp.inputs["Vector"])
    rust_n = t.noise(mp.outputs[0], 2.4, detail=6, rough=0.62)
    rust_fine = t.noise(pos, 14.0, detail=4, rough=0.65)
    rmask = t.maprange(t.math("ADD", rust_n, t.math("MULTIPLY", wear.outputs["Fac"], 0.42)), 0.62, 0.86)
    rust_col = t.ramp(rust_fine, [
        (0.0, (0.19, 0.08, 0.04)),
        (0.5, (0.34, 0.14, 0.06)),
        (1.0, (0.45, 0.21, 0.08)),
    ])
    col = t.mix(rmask, zinc, rust_col)
    # Moss/lichen near lower eaves
    moss_n = t.noise(pos, 3.2, detail=4)
    mmask = t.maprange(t.math("ADD", moss_n, t.math("MULTIPLY", wear.outputs["Fac"], 0.3)), 0.86, 0.98)
    col = t.mix(t.math("MULTIPLY", mmask, 0.55), col, (0.18, 0.24, 0.08))

    bsdf = t.i("ShaderNodeBsdfPrincipled", {"Roughness": 0.72, "Specular IOR Level": 0.38})
    t.link(col, bsdf.inputs["Base Color"])
    bump = t.i("ShaderNodeBump", {"Strength": 0.24, "Distance": 0.008})
    t.link(t.math("ADD", t.math("MULTIPLY", rust_fine, 0.5), t.math("MULTIPLY", rmask, 0.5)), bump.inputs["Height"])
    t.link(bump.outputs["Normal"], bsdf.inputs["Normal"])
    t.out(bsdf.outputs[0])
    return mat


# ---------------------------------------------------------------------------
# Build geometry, unwrap UVs, bake PBR textures, and export GLB!
# ---------------------------------------------------------------------------
print("Building Pennsylvania farmhouse geometry...")
ob_stone = build_stonework()
ob_wood = build_woodwork()
ob_trim = build_plaster_and_trim()
ob_roof = build_roof()

parts = [
    (ob_stone, make_stone_shader(), "farmhouse_stone", 0.91, 0.0),
    (ob_wood, make_wood_shader(), "farmhouse_wood", 0.82, 0.0),
    (ob_trim, make_plaster_trim_shader(), "farmhouse_trim", 0.92, 0.0),
    (ob_roof, make_roof_shader(), "farmhouse_roof", 0.68, 0.18),
]

scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
scene.cycles.samples = BAKE_SAMPLES

bake_cfg = scene.render.bake
bake_cfg.use_pass_direct = False
bake_cfg.use_pass_indirect = False
bake_cfg.use_pass_color = True

for ob, proc_mat, tag, rough_val, metal_val in parts:
    ob.data.materials.clear()
    ob.data.materials.append(proc_mat)
    bpy.ops.object.select_all(action="DESELECT")
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob
    # Apply bevel modifier
    bpy.ops.object.convert(target="MESH")
    print(f"  {tag}: {len(ob.data.polygons)} faces -> UV unwrapping...")
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(66), island_margin=0.002, area_weight=0.0)
    bpy.ops.uv.pack_islands(rotate=True, margin=0.002)
    bpy.ops.object.mode_set(mode="OBJECT")

# Bake each part with full mutual AO from the assembled house
for ob, proc_mat, tag, rough_val, metal_val in parts:
    print(f"  baking {tag} ({TEX_SIZE}x{TEX_SIZE})...")
    albedo = bpy.data.images.new(f"{tag}_albedo", TEX_SIZE, TEX_SIZE, alpha=False, float_buffer=False)
    albedo.colorspace_settings.name = "sRGB"
    normal = bpy.data.images.new(f"{tag}_normal", TEX_SIZE, TEX_SIZE, alpha=False, float_buffer=False)
    normal.colorspace_settings.name = "Non-Color"

    nt = proc_mat.node_tree
    target = nt.nodes.new("ShaderNodeTexImage")
    target.name = "bake_target"

    bpy.ops.object.select_all(action="DESELECT")
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob

    target.image = albedo
    nt.nodes.active = target
    bpy.ops.object.bake(type="DIFFUSE", pass_filter={"COLOR"}, margin=6, margin_type="EXTEND")

    target.image = normal
    nt.nodes.active = target
    bpy.ops.object.bake(type="NORMAL", normal_space="TANGENT", margin=6, margin_type="EXTEND")

    for img, suffix in ((albedo, "albedo.png"), (normal, "normal.png")):
        img.filepath_raw = os.path.join(BLEND_DIR, f"{tag}_{suffix}")
        img.file_format = "PNG"
        img.save()

    # Replace procedural node tree with clean glTF-compatible PBR material
    clean = bpy.data.materials.new(tag)
    cnt = clean.node_tree
    bsdf = cnt.nodes["Principled BSDF"]
    bsdf.inputs["Roughness"].default_value = rough_val
    bsdf.inputs["Metallic"].default_value = metal_val
    bsdf.inputs["Specular IOR Level"].default_value = 0.3

    tex_a = cnt.nodes.new("ShaderNodeTexImage")
    tex_a.image = albedo
    cnt.links.new(tex_a.outputs["Color"], bsdf.inputs["Base Color"])

    tex_n = cnt.nodes.new("ShaderNodeTexImage")
    tex_n.image = normal
    nmap = cnt.nodes.new("ShaderNodeNormalMap")
    cnt.links.new(tex_n.outputs["Color"], nmap.inputs["Color"])
    cnt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    ob.data.materials.clear()
    ob.data.materials.append(clean)

# Export clean GLB for Bevy
all_objs = [p[0] for p in parts]
bpy.ops.object.select_all(action="DESELECT")
for ob in all_objs:
    ob.select_set(True)
glb_path = os.path.join(GLB_DIR, "farmhouse.glb")
bpy.ops.export_scene.gltf(
    filepath=glb_path,
    export_format="GLB",
    use_selection=True,
    export_apply=True,
    export_yup=True,
    export_image_format="AUTO",
)
print(f"Exported {glb_path}")

# Save packed .blend asset
bpy.ops.file.pack_all()
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(BLEND_DIR, "farmhouse.blend"), compress=True)

# ---------------------------------------------------------------------------
# Verification renders (exterior South-East 3/4 view + vaulted open interior)
# ---------------------------------------------------------------------------
bpy.ops.mesh.primitive_circle_add(vertices=64, radius=32, fill_type="NGON", location=(0, 0, 0.0))
gnd = bpy.context.active_object
gm = bpy.data.materials.new("preview_ground")
gm.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.14, 0.25, 0.06, 1.0)
gm.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.95
gnd.data.materials.append(gm)

sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
sun.data.energy = 4.5
sun.data.color = (1.0, 0.90, 0.76)
# Sun shining from Northeast (+X, +Y, +Z in Blender)
sun.rotation_euler = Vector((-0.52, -0.64, -0.56)).to_track_quat("-Z", "Y").to_euler()
scene.collection.objects.link(sun)

fill = bpy.data.objects.new("fill", bpy.data.lights.new("fill", "POINT"))
fill.data.energy = 260.0
fill.data.color = (0.95, 0.92, 0.85)
fill.data.shadow_soft_size = 1.8
fill.location = (0.5, 0.0, 2.8)
scene.collection.objects.link(fill)

world = bpy.data.worlds.new("preview_world")
scene.world = world
world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.52, 0.66, 0.86, 1.0)
world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.85

cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
scene.collection.objects.link(cam)
scene.camera = cam
scene.cycles.samples = RENDER_SAMPLES
scene.cycles.use_denoising = True
scene.render.resolution_x, scene.render.resolution_y = 1280, 800
scene.view_settings.view_transform = "AgX"

views = [
    ("farmhouse_exterior.png", Vector((12.5, -14.8, 3.4)), Vector((-0.8, -1.5, 2.2)), 30),
    ("farmhouse_interior.png", Vector((4.8, -2.6, 1.95)), Vector((-3.2, 1.2, 2.1)), 22),
]
for fname, loc, target, lens in views:
    cam.data.lens = lens
    cam.location = loc
    cam.rotation_euler = (target - loc).to_track_quat("-Z", "Y").to_euler()
    scene.render.filepath = os.path.join(OUT_DIR, fname)
    bpy.ops.render.render(write_still=True)
    print(f"Rendered {fname}")
