"""Build and bake an antique run-down upright parlor piano with 61 individual playable keys.

Usage:
  blender -b --factory-startup -P blender/piano.py -- game/assets/piano blender/assets out/piano

Coordinate mapping (origin on floor under piano center; faces -Y in Blender -> +Z in Bevy):
  Blender +X -> Bevy +X (Bass on left -X, Treble on right +X!)
  Blender -Y -> Bevy +Z (Front of keyboard facing into room toward player)
  Blender +Z -> Bevy +Y (Up; Z=0 rests on floorboards)

Wait — check Bass-to-Treble orientation when facing the piano!
When the player stands at Bevy +Z looking toward -Z at the piano front:
  Player's LEFT hand is toward -X!
  Player's RIGHT hand is toward +X!
  So Bass (C2, MIDI 36) is at -X, Middle C (C4, MIDI 60) is near X=0, and Treble (C7, MIDI 96) is at +X!

Exports:
  <glb_dir>/piano.glb   (with named key nodes `key_36` .. `key_96` pivoted at their rear balance hinge)
  <blend_dir>/piano.blend
  <out_dir>/piano_hero.png
  <out_dir>/piano_keys_closeup.png
"""
import math
import os
import random
import sys

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
GLB_DIR = os.path.abspath(argv[0] if len(argv) > 0 else "game/assets/piano")
BLEND_DIR = os.path.abspath(argv[1] if len(argv) > 1 else "blender/assets")
OUT_DIR = os.path.abspath(argv[2] if len(argv) > 2 else "out/piano")
for d in (GLB_DIR, BLEND_DIR, OUT_DIR):
    os.makedirs(d, exist_ok=True)

TEX_SIZE = int(os.environ.get("PIANO_TEX", 1024))
BAKE_SAMPLES = int(os.environ.get("PIANO_BAKE_SAMPLES", 12))
RENDER_SAMPLES = int(os.environ.get("PIANO_RENDER_SAMPLES", 48))

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
rng = random.Random(1898)

# ---------------------------------------------------------------------------
# Shared Keyboard Geometry Constants (mirrored 1:1 in game/src/piano.rs!)
# ---------------------------------------------------------------------------
MIDI_FIRST = 36              # C2
MIDI_LAST = 96               # C7 (61 keys: 5 octaves, 36 white + 25 black)
NUM_WHITES = 36
WHITE_PITCH = 0.0335         # 33.5 mm center-to-center (total keyboard span = 1.206 m)
WHITE_GAP = 0.0015           # 1.5 mm gap between white keys
WHITE_W = WHITE_PITCH - WHITE_GAP
WHITE_LEN = 0.155            # 155 mm exposed length from hinge toward player
WHITE_H = 0.021              # 21 mm key block height

BLACK_W = 0.0185             # 18.5 mm base width
BLACK_LEN = 0.097            # 97 mm exposed length from hinge
BLACK_H = 0.015              # rises 14 mm above white key top (overlap 1 mm into white height)
BLACK_TAIL_CUT = 0.099       # where white key notch ends (2 mm clearance in front of black nose)

# Hinge line in Blender coords (by = -0.035 -> Bevy lz = +0.035; bz = +0.742 -> Bevy ly = +0.742)
HINGE_BY = -0.035
WHITE_TOP_Z = 0.752
HINGE_BZ = WHITE_TOP_Z - WHITE_H * 0.5  # 0.7415 m
BLACK_TOP_Z = WHITE_TOP_Z + 0.014       # 0.766 m

# Semitone classification within an octave (0=C .. 11=B)
IS_BLACK = [False, True, False, True, False, False, True, False, True, False, True, False]
# Subtle luthiery offsets (m) of black keys relative to boundary between adjacent white keys
BLACK_OFFSET = {
    1: -0.0015,   # C#
    3: +0.0015,   # D#
    6: -0.0018,   # F#
    8:  0.0000,   # G#
    10: +0.0018,  # A#
}


def compute_key_layout():
    """Return list of dicts describing all 61 keys (MIDI 36..=96)."""
    total_w = NUM_WHITES * WHITE_PITCH
    x0 = -0.5 * total_w  # -0.603 m
    whites_seen = 0
    white_x = {}
    keys = []
    for midi in range(MIDI_FIRST, MIDI_LAST + 1):
        semi = midi % 12
        if not IS_BLACK[semi]:
            cx = x0 + (whites_seen + 0.5) * WHITE_PITCH
            white_x[midi] = cx
            whites_seen += 1

    for midi in range(MIDI_FIRST, MIDI_LAST + 1):
        semi = midi % 12
        if not IS_BLACK[semi]:
            cx = white_x[midi]
            # Check left and right neighbors for black-key notches
            left_black = (midi - 1 >= MIDI_FIRST) and IS_BLACK[(midi - 1) % 12]
            right_black = (midi + 1 <= MIDI_LAST) and IS_BLACK[(midi + 1) % 12]
            notch_l = 0.0
            notch_r = 0.0
            if left_black:
                bx = (cx - 0.5 * WHITE_PITCH) + BLACK_OFFSET[(midi - 1) % 12]
                notch_l = max(0.0, (bx + BLACK_W * 0.5 + 0.0013) - (cx - WHITE_W * 0.5))
            if right_black:
                bx = (cx + 0.5 * WHITE_PITCH) + BLACK_OFFSET[(midi + 1) % 12]
                notch_r = max(0.0, (cx + WHITE_W * 0.5) - (bx - BLACK_W * 0.5 - 0.0013))
            keys.append({
                "midi": midi,
                "black": False,
                "cx": cx,
                "notch_l": notch_l,
                "notch_r": notch_r,
            })
        else:
            # Boundary between white key (midi-1) and (midi+1)
            left_wx = white_x[midi - 1]
            cx = (left_wx + 0.5 * WHITE_PITCH) + BLACK_OFFSET[semi]
            keys.append({
                "midi": midi,
                "black": True,
                "cx": cx,
            })
    return keys


# ---------------------------------------------------------------------------
# Mesh helper
# ---------------------------------------------------------------------------
class Part:
    def __init__(self, name):
        self.name = name
        self.bm = bmesh.new()
        self.l_rand = self.bm.verts.layers.float.new("rand")
        self.l_wear = self.bm.verts.layers.float.new("wear")

    def box(self, m, size, subdiv=0, jitter=0.0, rand_val=None, wear=0.3):
        before = set(self.bm.verts)
        res = bmesh.ops.create_cube(self.bm, size=1.0)
        if subdiv > 0:
            edges = list({e for v in res["verts"] for e in v.link_edges})
            bmesh.ops.subdivide_edges(self.bm, edges=edges, cuts=subdiv, use_grid_fill=True)
            verts = [v for v in self.bm.verts if v not in before]
        else:
            verts = list(res["verts"])
        rv = rng.random() if rand_val is None else rand_val
        for v in verts:
            u = v.co.copy()
            local = Vector((u.x * size[0], u.y * size[1], u.z * size[2]))
            if jitter > 0.0:
                local += Vector((rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1))) * jitter
            v.co = m @ local
            v[self.l_rand] = rv
            v[self.l_wear] = wear

    def cyl(self, m, r0, r1, h, segs=12, rand_val=None, wear=0.3):
        before = set(self.bm.verts)
        bmesh.ops.create_cone(self.bm, cap_ends=True, cap_tris=False, segments=segs,
                              radius1=r0, radius2=r1, depth=h, matrix=m)
        rv = rng.random() if rand_val is None else rand_val
        for v in self.bm.verts:
            if v not in before:
                v[self.l_rand] = rv
                v[self.l_wear] = wear

    def finish(self, bevel=0.004, segs=1, smooth=False):
        bmesh.ops.recalc_face_normals(self.bm, faces=self.bm.faces)
        me = bpy.data.meshes.new(self.name)
        self.bm.to_mesh(me)
        self.bm.free()
        for p in me.polygons:
            p.use_smooth = smooth
        ob = bpy.data.objects.new(self.name, me)
        scene.collection.objects.link(ob)
        if bevel > 0.0:
            bev = ob.modifiers.new("bevel", "BEVEL")
            bev.width = bevel
            bev.segments = segs
            bev.use_clamp_overlap = True
            bev.limit_method = "ANGLE"
            bev.angle_limit = math.radians(32)
        return ob


# ---------------------------------------------------------------------------
# 1. Antique Walnut Upright Piano Cabinet & Slid-Aside Wooden Bench
# ---------------------------------------------------------------------------
def build_piano_case():
    p = Part("piano_case")

    W = 1.48           # full case width
    KB_W = 1.216       # inner cheek-to-cheek keybed opening

    # Base plinth & toe blocks (Z: 0.02..0.11, Y: -0.06..+0.30)
    p.box(Matrix.Translation((0.0, 0.13, 0.075)), (W - 0.04, 0.36, 0.11), wear=0.65)
    for sx in (-1.0, 1.0):
        # Projecting toe legs reaching out under keybed corners (Y: +0.26 out to -0.28)
        p.box(Matrix.Translation((sx * (W * 0.5 - 0.065), -0.01, 0.065)), (0.11, 0.56, 0.09), wear=0.75)
        # Turned/chamfered front legs supporting the keybed cheeks (Z: 0.11..0.67, Y = -0.22)
        lx = sx * (W * 0.5 - 0.065)
        p.cyl(Matrix.Translation((lx, -0.22, 0.16)), 0.048, 0.038, 0.10, segs=10, wear=0.6)
        p.cyl(Matrix.Translation((lx, -0.22, 0.39)), 0.036, 0.044, 0.38, segs=10, wear=0.45)
        p.cyl(Matrix.Translation((lx, -0.22, 0.62)), 0.052, 0.048, 0.10, segs=10, wear=0.5)
        # Curved/angled decorative corbel under keybed
        p.box(Matrix.Translation((lx, -0.10, 0.58)) @ Matrix.Rotation(0.45, 4, "X"), (0.07, 0.24, 0.08), wear=0.45)

    # Full-height side gable panels (X = ±0.705, thickness 0.07)
    for sx in (-1.0, 1.0):
        xc = sx * (W * 0.5 - 0.035)
        # Main rear upright side (Y: -0.03..+0.30, Z: 0.12..1.25)
        p.box(Matrix.Translation((xc, 0.135, 0.685)), (0.07, 0.33, 1.13), wear=0.42)
        # Projecting keybed cheek arm (Y: -0.27..-0.01, Z: 0.67..0.84)
        p.box(Matrix.Translation((xc, -0.14, 0.755)), (0.07, 0.27, 0.17), wear=0.55)
        # Cheek block right beside outer keys
        bx_in = sx * (KB_W * 0.5 + 0.031)
        p.box(Matrix.Translation((bx_in, -0.115, 0.748)), (0.058, 0.21, 0.055), wear=0.5)

    # Soundboard back & heavy wooden back posts
    p.box(Matrix.Translation((0.0, 0.27, 0.69)), (W - 0.12, 0.045, 1.12), wear=0.5)
    for k in range(5):
        px = -0.56 + k * 0.28
        p.box(Matrix.Translation((px, 0.295, 0.68)), (0.075, 0.045, 1.12), wear=0.6)

    # Lower knee-panel front board (under keybed: Y = +0.01, Z: 0.13..0.67) with recessed moldings
    p.box(Matrix.Translation((0.0, 0.02, 0.40)), (W - 0.13, 0.035, 0.54), wear=0.48)
    for px in (-0.42, 0.0, 0.42):
        p.box(Matrix.Translation((px, 0.00, 0.40)), (0.34, 0.018, 0.38), rand_val=0.25, wear=0.55)

    # Keybed table & front slip-rail (key bottoms sit above Z = 0.720; keybed top at Z = 0.718)
    p.box(Matrix.Translation((0.0, -0.12, 0.692)), (W - 0.08, 0.32, 0.052), wear=0.52)
    # Key slip rail in front of white key tips (white tips reach Y = -0.190; rail sits at Y = -0.222, top Z = 0.733 so depressed keys stay nicely visible!)
    p.box(Matrix.Translation((0.0, -0.222, 0.700)), (KB_W + 0.12, 0.042, 0.066), wear=0.62)

    # Nameboard / open fallboard & music desk behind keys (hinge is at Y = -0.035)
    p.box(Matrix.Translation((0.0, -0.012, 0.795)), (KB_W + 0.10, 0.036, 0.095), wear=0.45)
    # Open vertical fallboard lid & projecting music ledge
    p.box(Matrix.Translation((0.0, 0.002, 0.875)) @ Matrix.Rotation(-0.12, 4, "X"),
          (KB_W + 0.06, 0.024, 0.12), wear=0.4)
    p.box(Matrix.Translation((0.0, -0.042, 0.852)), (0.76, 0.065, 0.018), wear=0.55)

    # Upper front cabinet panel — run-down detail: left & right framed panels, center aperture ajar/open
    # showing the gilded cast-iron harp & strings inside!
    p.box(Matrix.Translation((0.0, 0.015, 0.90)), (W - 0.13, 0.04, 0.08), wear=0.45)
    p.box(Matrix.Translation((0.0, 0.015, 1.21)), (W - 0.13, 0.045, 0.08), wear=0.42)
    for sx in (-1.0, 1.0):
        p.box(Matrix.Translation((sx * 0.46, 0.018, 1.055)), (0.40, 0.034, 0.25), wear=0.48)
        p.box(Matrix.Translation((sx * 0.46, 0.002, 1.055)), (0.28, 0.016, 0.17), rand_val=0.22, wear=0.52)
    # Center panel slightly tilted/propped askew as if worn loose on one latch
    p.box(Matrix.Translation((0.0, 0.032, 1.055)) @ Euler((0.06, 0.04, 0.02)).to_matrix().to_4x4(),
          (0.46, 0.022, 0.19), wear=0.60)

    # Top lid (slightly overhang moldings, one end slightly ajar for vintage character)
    p.box(Matrix.Translation((0.0, 0.135, 1.265)) @ Matrix.Rotation(0.008, 4, "Y"),
          (W + 0.03, 0.37, 0.036), wear=0.52)

    # Slid-aside matching wooden piano bench (placed to the left-front X=-1.08, Y=-0.68, rotated 18 deg
    # so the player can walk right up close to the keyboard without bumping into the bench!)
    bm = Matrix.Translation((-1.08, -0.68, 0.0)) @ Matrix.Rotation(math.radians(20), 4, "Z")
    p.box(bm @ Matrix.Translation((0.0, 0.0, 0.475)), (0.76, 0.36, 0.045), wear=0.62)
    p.box(bm @ Matrix.Translation((0.0, 0.0, 0.425)), (0.68, 0.29, 0.065), wear=0.55)
    for lx in (-0.30, 0.30):
        for ly in (-0.12, 0.12):
            p.cyl(bm @ Matrix.Translation((lx, ly, 0.20)), 0.018, 0.028, 0.40, segs=8, wear=0.65)

    return p.finish(bevel=0.004, segs=1, smooth=False)


# ---------------------------------------------------------------------------
# 2. Brass Pedals, Gilded Harp, Strings, Red Keybed Felt & Sheet Music
# ---------------------------------------------------------------------------
def build_piano_details():
    d = Part("piano_details")

    # Red punchings / nameboard felt strip right along the rear of the keys (rand=0.10 -> deep crimson felt)
    d.box(Matrix.Translation((0.0, HINGE_BY + 0.006, WHITE_TOP_Z + 0.004)), (1.21, 0.016, 0.012), rand_val=0.10)

    # Gilded cast-iron harp plate & diagonal copper bass strings visible behind the center aperture (rand=0.50 -> antique gold/brass)
    d.box(Matrix.Translation((0.0, 0.09, 0.98)), (1.26, 0.018, 0.48), rand_val=0.50)
    for k in range(18):
        sx = -0.36 + k * 0.042
        ang = -0.22 if k < 7 else 0.04
        d.cyl(Matrix.Translation((sx, 0.074, 1.05)) @ Matrix.Rotation(ang, 4, "Y"),
              0.0025, 0.0025, 0.30, segs=6, rand_val=0.55 if k < 7 else 0.72)

    # 3 worn brass pedals at the bottom plinth (sustain, practice, una corda)
    for px in (-0.13, 0.0, 0.13):
        d.box(Matrix.Translation((px, -0.05, 0.075)) @ Matrix.Rotation(0.18, 4, "X"),
              (0.032, 0.11, 0.014), rand_val=0.50)
    # Little brass leg casters
    for sx in (-1.0, 1.0):
        d.cyl(Matrix.Translation((sx * 0.675, -0.22, 0.018)) @ Matrix.Rotation(math.pi * 0.5, 4, "Y"),
              0.018, 0.018, 0.016, segs=10, rand_val=0.50)

    # Yellowed sheet music resting nicely on the music desk (rand=0.92 -> aged parchment with staff lines)
    sm = Matrix.Translation((-0.03, -0.036, 0.968)) @ Euler((-0.18, 0.015, -0.025)).to_matrix().to_4x4()
    d.box(sm, (0.34, 0.006, 0.24), subdiv=1, jitter=0.0003, rand_val=0.92)

    return d.finish(bevel=0.0015, segs=1, smooth=False)


# ---------------------------------------------------------------------------
# 3. All 61 Individual Playable Keys (`key_36` .. `key_96`)
# ---------------------------------------------------------------------------
def make_white_key_mesh(info, mat):
    """Build a notched white key mesh in local space relative to its rear hinge (0, 0, 0).
    In local space:
      X: across key width [-WHITE_W/2, +WHITE_W/2]
      Y: 0 (at hinge) out to -WHITE_LEN (-0.155 m toward player -> +Z in Bevy!)
      Z: [-WHITE_H/2, +WHITE_H/2] (so top is +WHITE_H/2)
    """
    midi = info["midi"]
    nl = info["notch_l"]
    nr = info["notch_r"]
    hw = WHITE_W * 0.5
    hz = WHITE_H * 0.5

    # 2D polygon in XY (counter-clockwise from top view)
    x_tl = -hw + nl
    x_tr = hw - nr
    y_cut = -BLACK_TAIL_CUT
    y_tip = -WHITE_LEN

    poly = []
    poly.append((x_tl, 0.0))
    if nl > 1e-4:
        poly.append((x_tl, y_cut))
        poly.append((-hw, y_cut))
    poly.append((-hw, y_tip))
    poly.append((hw, y_tip))
    if nr > 1e-4:
        poly.append((hw, y_cut))
        poly.append((x_tr, y_cut))
    poly.append((x_tr, 0.0))

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    top_vs = [bm.verts.new((x, y, hz)) for x, y in poly]
    bot_vs = [bm.verts.new((x, y, -hz)) for x, y in poly]
    f_top = bm.faces.new(top_vs)
    f_bot = bm.faces.new(list(reversed(bot_vs)))
    n = len(poly)
    for i in range(n):
        j = (i + 1) % n
        bm.faces.new((bot_vs[i], bot_vs[j], top_vs[j], top_vs[i]))

    # Bevel top edges slightly so keys catch specular highlights individually!
    top_edges = list(f_top.edges)
    bmesh.ops.bevel(bm, geom=top_edges, offset=0.0012, segments=1, affect="EDGES")
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    # Give each key a unique UV slice on the aged-ivory texture so every key has distinct patina
    u_slot = ((midi - MIDI_FIRST) % 19) / 19.0
    v_slot = ((midi - MIDI_FIRST) // 19) / 4.0
    for f in bm.faces:
        for loop in f.loops:
            co = loop.vert.co
            u = u_slot + ((co.x + hw) / max(WHITE_W, 1e-4)) * (0.85 / 19.0)
            v = v_slot + ((-co.y) / WHITE_LEN) * 0.22
            loop[uv_layer].uv = (max(0.002, min(0.998, u)), max(0.002, min(0.998, v)))

    name = f"key_{midi}"
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.materials.append(mat)
    ob = bpy.data.objects.new(name, me)
    ob.location = (info["cx"], HINGE_BY, HINGE_BZ)
    scene.collection.objects.link(ob)
    return ob


def make_black_key_mesh(info, mat):
    """Build a tapered ebony sharp key in local space relative to its rear hinge (0, 0, 0).
    Hinge Z is set to HINGE_BZ + 0.012 so pivoting rotates around the rear key lever.
    """
    midi = info["midi"]
    hw_bot = BLACK_W * 0.5
    hw_top = BLACK_W * 0.42
    z_bot = WHITE_TOP_Z - 0.002 - (HINGE_BZ + 0.012)
    z_top = BLACK_TOP_Z - (HINGE_BZ + 0.012)
    y_tip_bot = -BLACK_LEN
    y_tip_top = -(BLACK_LEN - 0.007)  # angled front nose of a real ebony piano sharp!

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    b0 = bm.verts.new((-hw_bot, 0.0, z_bot))
    b1 = bm.verts.new((-hw_bot, y_tip_bot, z_bot))
    b2 = bm.verts.new((hw_bot, y_tip_bot, z_bot))
    b3 = bm.verts.new((hw_bot, 0.0, z_bot))

    t0 = bm.verts.new((-hw_top, 0.0, z_top))
    t1 = bm.verts.new((-hw_top, y_tip_top, z_top))
    t2 = bm.verts.new((hw_top, y_tip_top, z_top))
    t3 = bm.verts.new((hw_top, 0.0, z_top))

    f_top = bm.faces.new((t0, t1, t2, t3))
    bm.faces.new((b3, b2, b1, b0))
    bm.faces.new((b0, b1, t1, t0))
    bm.faces.new((b1, b2, t2, t1))
    bm.faces.new((b2, b3, t3, t2))
    bm.faces.new((b3, b0, t0, t3))

    bmesh.ops.bevel(bm, geom=list(f_top.edges), offset=0.001, segments=1, affect="EDGES")
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    u_slot = ((midi - MIDI_FIRST) % 17) / 17.0
    for f in bm.faces:
        for loop in f.loops:
            co = loop.vert.co
            u = u_slot + ((co.x + hw_bot) / BLACK_W) * (0.8 / 17.0)
            v = 0.05 + ((-co.y) / BLACK_LEN) * 0.9
            loop[uv_layer].uv = (max(0.002, min(0.998, u)), max(0.002, min(0.998, v)))

    name = f"key_{midi}"
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.materials.append(mat)
    ob = bpy.data.objects.new(name, me)
    ob.location = (info["cx"], HINGE_BY, HINGE_BZ + 0.012)
    scene.collection.objects.link(ob)
    return ob


# ---------------------------------------------------------------------------
# Shaders & Textures
# ---------------------------------------------------------------------------
def make_ivory_material():
    """Generate a 512x512 aged-ivory texture with yellowing patina & subtle key-to-key warmth."""
    S = 256
    img = bpy.data.images.new("piano_ivory_albedo", S, S, alpha=False)
    img.colorspace_settings.name = "sRGB"
    px = [0.0] * (S * S * 4)
    r_ivory = random.Random(404)
    col_bias = [r_ivory.uniform(-0.035, 0.035) for _ in range(20)]
    for j in range(S):
        v = j / S
        # Slight finger wear yellowing toward front of key (higher v % 0.25)
        front = (v * 4.0) % 1.0
        for i in range(S):
            u = i / S
            slot = min(19, int(u * 19))
            bias = col_bias[slot]
            grain = 0.018 * math.sin(v * 140.0 + math.sin(u * 90.0) * 1.5)
            wear_y = 0.045 * max(0.0, front - 0.35)
            r = min(1.0, max(0.0, 0.88 + bias + grain + wear_y * 0.4))
            g = min(1.0, max(0.0, 0.84 + bias * 0.9 + grain - wear_y * 0.2))
            b = min(1.0, max(0.0, 0.72 + bias * 0.7 + grain - wear_y * 1.1))
            idx = (j * S + i) * 4
            px[idx:idx + 4] = [r, g, b, 1.0]
    img.pixels.foreach_set(px)
    img.filepath_raw = os.path.join(BLEND_DIR, "piano_ivory_albedo.png")
    img.file_format = "PNG"
    img.save()

    mat = bpy.data.materials.new("piano_ivory")
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Roughness"].default_value = 0.34
    bsdf.inputs["Specular IOR Level"].default_value = 0.45
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    return mat


def make_ebony_material():
    """Generate a 256x256 satin worn ebony wood texture for sharp keys."""
    S = 256
    img = bpy.data.images.new("piano_ebony_albedo", S, S, alpha=False)
    img.colorspace_settings.name = "sRGB"
    px = [0.0] * (S * S * 4)
    for j in range(S):
        v = j / S
        for i in range(S):
            u = i / S
            grain = 0.012 * math.sin(v * 190.0 + u * 40.0)
            front_rub = 0.035 * max(0.0, v - 0.65)
            base = 0.085 + grain + front_rub
            idx = (j * S + i) * 4
            px[idx:idx + 4] = [base * 1.08, base * 0.98, base * 0.92, 1.0]
    img.pixels.foreach_set(px)
    img.filepath_raw = os.path.join(BLEND_DIR, "piano_ebony_albedo.png")
    img.file_format = "PNG"
    img.save()

    mat = bpy.data.materials.new("piano_ebony")
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Roughness"].default_value = 0.38
    bsdf.inputs["Specular IOR Level"].default_value = 0.42
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    return mat


def make_walnut_proc_shader():
    """Aged dark American walnut / mahogany cabinet shader with scuffed varnish & AO."""
    mat = bpy.data.materials.new("piano_walnut_proc")
    nt = mat.node_tree
    nt.nodes.clear()
    N, L = nt.nodes.new, nt.links.new

    tc = N("ShaderNodeTexCoord")
    mp = N("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (1.2, 4.5, 2.2)
    L(tc.outputs["Object"], mp.inputs["Vector"])

    n_grain = N("ShaderNodeTexNoise")
    n_grain.inputs["Scale"].default_value = 9.0
    n_grain.inputs["Detail"].default_value = 6.0
    n_grain.inputs["Roughness"].default_value = 0.6
    n_grain.inputs["Distortion"].default_value = 0.45
    L(mp.outputs["Vector"], n_grain.inputs["Vector"])

    wear = N("ShaderNodeAttribute")
    wear.attribute_name = "wear"
    wear.attribute_type = "GEOMETRY"

    ramp = N("ShaderNodeValToRGB")
    cr = ramp.color_ramp
    cr.elements[0].position, cr.elements[0].color = 0.2, (0.065, 0.032, 0.018, 1.0)
    cr.elements[1].position, cr.elements[1].color = 0.8, (0.165, 0.082, 0.042, 1.0)
    e = cr.elements.new(0.5)
    e.color = (0.115, 0.055, 0.028, 1.0)
    L(n_grain.outputs["Fac"], ramp.inputs["Fac"])

    # Scuffed pale worn edges where wear is higher
    ao = N("ShaderNodeAmbientOcclusion")
    ao.samples = 8
    ao.inputs["Distance"].default_value = 0.16

    ao_rng = N("ShaderNodeMapRange")
    ao_rng.inputs["From Min"].default_value = 0.3
    ao_rng.inputs["From Max"].default_value = 0.9
    ao_rng.inputs["To Min"].default_value = 0.52
    ao_rng.inputs["To Max"].default_value = 1.05
    L(ao.outputs["AO"], ao_rng.inputs["Value"])

    mul = N("ShaderNodeMix")
    mul.data_type = "RGBA"
    mul.blend_type = "MULTIPLY"
    mul.inputs[0].default_value = 1.0
    cols = [s for s in mul.inputs if s.type == "RGBA"]
    L(ramp.outputs["Color"], cols[0])
    L(ao_rng.outputs["Result"], cols[1])

    bsdf = N("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.58
    bsdf.inputs["Specular IOR Level"].default_value = 0.38
    L([s for s in mul.outputs if s.type == "RGBA"][0], bsdf.inputs["Base Color"])

    bump = N("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.16
    bump.inputs["Distance"].default_value = 0.004
    L(n_grain.outputs["Fac"], bump.inputs["Height"])
    L(bump.outputs["Normal"], bsdf.inputs["Normal"])

    out = N("ShaderNodeOutputMaterial")
    L(bsdf.outputs[0], out.inputs["Surface"])
    return mat


def make_details_proc_shader():
    """Crimson felt (rand=0.10), tarnished brass/harp (rand=0.50), steel strings (rand=0.72), aged sheet music (rand=0.92)."""
    mat = bpy.data.materials.new("piano_details_proc")
    nt = mat.node_tree
    nt.nodes.clear()
    N, L = nt.nodes.new, nt.links.new

    rand = N("ShaderNodeAttribute")
    rand.attribute_name = "rand"
    rand.attribute_type = "GEOMETRY"

    tc = N("ShaderNodeTexCoord")
    sep = N("ShaderNodeSeparateXYZ")
    L(tc.outputs["Object"], sep.inputs[0])

    ramp = N("ShaderNodeValToRGB")
    cr = ramp.color_ramp
    cr.interpolation = "CONSTANT"
    cr.elements[0].position, cr.elements[0].color = 0.0, (0.34, 0.04, 0.05, 1.0)     # crimson felt
    cr.elements[1].position, cr.elements[1].color = 0.85, (0.76, 0.70, 0.54, 1.0)    # aged sheet music
    e1 = cr.elements.new(0.35)
    e1.color = (0.48, 0.36, 0.14, 1.0)                                               # tarnished brass/gilded harp
    e2 = cr.elements.new(0.65)
    e2.color = (0.42, 0.42, 0.44, 1.0)                                               # steel strings
    L(rand.outputs["Fac"], ramp.inputs["Fac"])

    # Faint musical staff lines on the sheet music (rand > 0.85)
    staff = N("ShaderNodeMath")
    staff.operation = "SINE"
    mul_z = N("ShaderNodeMath")
    mul_z.operation = "MULTIPLY"
    mul_z.inputs[1].default_value = 260.0
    L(sep.outputs["Z"], mul_z.inputs[0])
    L(mul_z.outputs[0], staff.inputs[0])

    is_sheet = N("ShaderNodeMapRange")
    is_sheet.inputs["From Min"].default_value = 0.85
    is_sheet.inputs["From Max"].default_value = 0.90
    L(rand.outputs["Fac"], is_sheet.inputs["Value"])

    line_mask = N("ShaderNodeMapRange")
    line_mask.inputs["From Min"].default_value = 0.82
    line_mask.inputs["From Max"].default_value = 0.98
    line_mask.inputs["To Min"].default_value = 0.0
    line_mask.inputs["To Max"].default_value = 0.35
    L(staff.outputs[0], line_mask.inputs["Value"])

    ink_fac = N("ShaderNodeMath")
    ink_fac.operation = "MULTIPLY"
    L(is_sheet.outputs["Result"], ink_fac.inputs[0])
    L(line_mask.outputs["Result"], ink_fac.inputs[1])

    mx = N("ShaderNodeMix")
    mx.data_type = "RGBA"
    L(ink_fac.outputs[0], mx.inputs[0])
    cols = [s for s in mx.inputs if s.type == "RGBA"]
    L(ramp.outputs["Color"], cols[0])
    cols[1].default_value = (0.18, 0.15, 0.12, 1.0)

    bsdf = N("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.52
    bsdf.inputs["Metallic"].default_value = 0.25
    L([s for s in mx.outputs if s.type == "RGBA"][0], bsdf.inputs["Base Color"])

    out = N("ShaderNodeOutputMaterial")
    L(bsdf.outputs[0], out.inputs["Surface"])
    return mat


# ---------------------------------------------------------------------------
# Assemble, Bake Case & Details, Create 61 Keys, Export GLB!
# ---------------------------------------------------------------------------
print("Building antique upright piano...")
ob_case = build_piano_case()
ob_details = build_piano_details()
mat_ivory = make_ivory_material()
mat_ebony = make_ebony_material()

key_objs = []
for info in compute_key_layout():
    if info["black"]:
        key_objs.append(make_black_key_mesh(info, mat_ebony))
    else:
        key_objs.append(make_white_key_mesh(info, mat_ivory))
print(f"  built {len(key_objs)} individual playable keys (MIDI {MIDI_FIRST}..{MIDI_LAST})")

scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
scene.cycles.samples = BAKE_SAMPLES
bake_cfg = scene.render.bake
bake_cfg.use_pass_direct = False
bake_cfg.use_pass_indirect = False
bake_cfg.use_pass_color = True

for ob, proc_mat, tag, rough_v, metal_v, tex_s in (
    (ob_case, make_walnut_proc_shader(), "piano_case", 0.56, 0.0, TEX_SIZE),
    (ob_details, make_details_proc_shader(), "piano_details", 0.50, 0.25, 512),
):
    ob.data.materials.clear()
    ob.data.materials.append(proc_mat)
    bpy.ops.object.select_all(action="DESELECT")
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob
    bpy.ops.object.convert(target="MESH")
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(66), island_margin=0.003, area_weight=0.0)
    bpy.ops.uv.pack_islands(rotate=True, margin=0.003)
    bpy.ops.object.mode_set(mode="OBJECT")

    albedo = bpy.data.images.new(f"{tag}_albedo", tex_s, tex_s, alpha=False)
    albedo.colorspace_settings.name = "sRGB"
    normal = bpy.data.images.new(f"{tag}_normal", tex_s, tex_s, alpha=False)
    normal.colorspace_settings.name = "Non-Color"

    nt = proc_mat.node_tree
    target = nt.nodes.new("ShaderNodeTexImage")
    target.image = albedo
    nt.nodes.active = target
    bpy.ops.object.bake(type="DIFFUSE", pass_filter={"COLOR"}, margin=4, margin_type="EXTEND")

    target.image = normal
    nt.nodes.active = target
    bpy.ops.object.bake(type="NORMAL", normal_space="TANGENT", margin=4, margin_type="EXTEND")

    for img, suf in ((albedo, "albedo.png"), (normal, "normal.png")):
        img.filepath_raw = os.path.join(BLEND_DIR, f"{tag}_{suf}")
        img.file_format = "PNG"
        img.save()

    clean = bpy.data.materials.new(tag)
    cnt = clean.node_tree
    bsdf = cnt.nodes["Principled BSDF"]
    bsdf.inputs["Roughness"].default_value = rough_v
    bsdf.inputs["Metallic"].default_value = metal_v
    bsdf.inputs["Specular IOR Level"].default_value = 0.38

    ta = cnt.nodes.new("ShaderNodeTexImage")
    ta.image = albedo
    cnt.links.new(ta.outputs["Color"], bsdf.inputs["Base Color"])

    tn = cnt.nodes.new("ShaderNodeTexImage")
    tn.image = normal
    nm = cnt.nodes.new("ShaderNodeNormalMap")
    cnt.links.new(tn.outputs["Color"], nm.inputs["Color"])
    cnt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])

    ob.data.materials.clear()
    ob.data.materials.append(clean)

# Export piano.glb with all 61 named key nodes (`key_36`..`key_96`) preserving their local hinge pivots!
export_objs = [ob_case, ob_details] + key_objs
bpy.ops.object.select_all(action="DESELECT")
for ob in export_objs:
    ob.select_set(True)

glb_path = os.path.join(GLB_DIR, "piano.glb")
bpy.ops.export_scene.gltf(
    filepath=glb_path,
    export_format="GLB",
    use_selection=True,
    export_apply=True,
    export_yup=True,
    export_image_format="AUTO",
)
print(f"Exported {glb_path}")

bpy.ops.file.pack_all()
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(BLEND_DIR, "piano.blend"), compress=True)

# ---------------------------------------------------------------------------
# Verification renders
# ---------------------------------------------------------------------------
bpy.ops.mesh.primitive_circle_add(vertices=48, radius=5.0, fill_type="NGON", location=(0, 0, 0.0))
fl = bpy.context.active_object
fm = bpy.data.materials.new("floor_prev")
fm.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.20, 0.14, 0.09, 1.0)
fl.data.materials.append(fm)

key_light = bpy.data.objects.new("key_light", bpy.data.lights.new("key_light", "AREA"))
key_light.data.energy = 140.0
key_light.data.size = 2.0
key_light.data.color = (1.0, 0.93, 0.82)
key_light.location = (1.2, -2.0, 2.4)
key_light.rotation_euler = (Vector((0, -0.1, 0.8)) - key_light.location).to_track_quat("-Z", "Y").to_euler()
scene.collection.objects.link(key_light)

world = bpy.data.worlds.new("pw")
scene.world = world
world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.35, 0.36, 0.38, 1.0)
world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.7

cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
scene.collection.objects.link(cam)
scene.camera = cam
scene.cycles.samples = RENDER_SAMPLES
scene.cycles.use_denoising = True
scene.render.resolution_x, scene.render.resolution_y = 1100, 800
scene.view_settings.view_transform = "AgX"

for fname, loc, target, lens in (
    ("piano_hero.png", Vector((1.25, -2.15, 1.42)), Vector((-0.15, -0.05, 0.72)), 36),
    ("piano_keys_closeup.png", Vector((0.18, -0.82, 1.18)), Vector((0.0, -0.11, 0.75)), 34),
):
    cam.data.lens = lens
    cam.location = loc
    cam.rotation_euler = (target - loc).to_track_quat("-Z", "Y").to_euler()
    scene.render.filepath = os.path.join(OUT_DIR, fname)
    bpy.ops.render.render(write_still=True)
    print(f"Rendered {fname}")
