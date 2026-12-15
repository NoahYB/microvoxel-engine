"""A small ruined round tower of mossy stone, on a grassy knoll.

blender -b --factory-startup -P blender/tower.py -- out/tower

Env: TOWER_SAMPLES (default 160), TOWER_W/TOWER_H (render size),
TOWER_GRASS=0 to skip the grass (fast previews), TOWER_CAM=name to pick a view.

Writes <out>/tower.blend (the model and scene), <out>/tower.glb (the tower
alone, baked texture) when TOWER_BAKE=1, and a render per camera view.
"""
import math
import os
import random
import sys

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector, noise

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
OUT = os.path.abspath(argv[0] if argv else "out/tower")
os.makedirs(OUT, exist_ok=True)
SAMPLES = int(os.environ.get("TOWER_SAMPLES", 160))
RES = (int(os.environ.get("TOWER_W", 1600)), int(os.environ.get("TOWER_H", 1000)))
GRASS = os.environ.get("TOWER_GRASS", "1") != "0"
ONLY_CAM = os.environ.get("TOWER_CAM")

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
rng = random.Random(11)
TAU = math.tau

# ---------------------------------------------------------------------------
# Shape of the ruin
# ---------------------------------------------------------------------------
R = 2.35          # outer radius
T = 0.78          # wall thickness
RI = R - T        # inner radius
COLLAPSE = math.radians(-38)   # where the wall fell, toward the camera's right
SHARD = math.radians(125)      # the tallest surviving piece, behind left
SUN_AZ = math.radians(218)     # sun low on the left, in front
SUN_EL = math.radians(15)


def angdiff(a, b):
    return (a - b + math.pi) % TAU - math.pi


def ground(x, y):
    """A gentle knoll the tower stands on, rolling away into meadow."""
    r = math.hypot(x, y)
    h = 0.75 * math.exp(-(r / 11.0) ** 2)
    h += 0.9 * noise.noise(Vector((x / 26.0, y / 26.0, 0.3)))
    h += 0.18 * noise.noise(Vector((x / 6.0, y / 6.0, 1.7)))
    # far hills rise to close the view
    h += 7.0 * max(0.0, (r - 60.0) / 140.0) ** 1.6 * (0.6 + 0.4 * noise.noise(Vector((x / 70.0, y / 70.0, 4.0))))
    return h


def top_height(theta):
    """The broken crown: ragged all round, a deep bite where it fell, one tall shard."""
    p = Vector((math.cos(theta) * 1.2, math.sin(theta) * 1.2, 0.4))
    h = 5.0 + 0.5 * noise.noise(p) + 0.22 * noise.noise(p * 3.3 + Vector((5, 0, 0)))
    h -= 2.9 * math.exp(-(angdiff(theta, COLLAPSE) / 0.5) ** 2)
    h += 1.3 * math.exp(-(angdiff(theta, SHARD) / 0.32) ** 2)
    return h


class Opening:
    """An arched hole through the wall, at angle theta, bottom z0."""

    def __init__(self, theta, z0, width, spring, ring=0.36, pad=0.40, quoins=True, sill=False):
        self.theta, self.z0, self.w, self.spring = theta, z0, width, spring
        self.ring, self.pad, self.quoins, self.sill = ring, pad, quoins, sill
        self.zs = z0 + spring          # where the arch springs
        self.r = width / 2             # arch radius

    def halfwidth(self, za, zb):
        """Half width (in wall arc-length) the hole and its dressed stones take between za and zb."""
        lo, hi = self.z0 - (0.12 if self.sill else 0.0), self.zs + self.r + self.ring + 0.02
        if zb <= lo or za >= hi:
            return None
        if za <= self.zs:
            return self.r + self.pad
        ro = self.r + self.ring + 0.02
        return math.sqrt(max(0.0, ro * ro - (za - self.zs) ** 2))


ground_door = ground(R * math.cos(math.radians(-104)), R * math.sin(math.radians(-104)))
OPENINGS = [
    Opening(math.radians(-104), ground_door - 0.08, 1.05, 1.55),                        # door
    Opening(math.radians(-152), 3.15, 0.55, 0.75, ring=0.26, pad=0.30, sill=True),      # little window
    Opening(math.radians(160), 2.05, 0.2, 0.75, ring=0.2, pad=0.26, sill=True),         # arrow slit
    Opening(math.radians(60), 3.3, 0.5, 0.7, ring=0.26, pad=0.3, sill=True),            # back window
]


# ---------------------------------------------------------------------------
# Stones: one mesh, every stone its own island, with per-stone attributes
# ---------------------------------------------------------------------------
class Stones:
    def __init__(self):
        self.bm = bmesh.new()
        self.rand = self.bm.verts.layers.float.new("rand")
        self.moss = self.bm.verts.layers.float.new("moss")
        self.deform = self.bm.verts.layers.deform.verify()
        self.count = 0

    def box(self, m, size, jitter=0.02, moss=0.0, ivy=0.0, rough=1.0):
        """A hand-cut block: a box of `size` (depth, width, height) with its corners nudged."""
        n0 = len(self.bm.verts)
        res = bmesh.ops.create_cube(self.bm, size=1.0)
        bmesh.ops.subdivide_edges(self.bm, edges=list({e for v in res["verts"] for e in v.link_edges}), cuts=1, use_grid_fill=True)
        self.bm.verts.ensure_lookup_table()
        verts = [self.bm.verts[i] for i in range(n0, len(self.bm.verts))]
        r = rng.random()
        bulge = rng.uniform(0.01, 0.035) * rough
        for v in verts:
            u = v.co.copy()
            local = Vector((u.x * size[0], u.y * size[1], u.z * size[2]))
            # faces swell a little in the middle, like weathered stone
            flat = sum(1 for c in u if abs(c) < 1e-4)
            if flat:
                local += Vector((math.copysign(1, u.x) if abs(u.x) > 0.4 else 0, math.copysign(1, u.y) if abs(u.y) > 0.4 else 0,
                                 math.copysign(1, u.z) if abs(u.z) > 0.4 else 0)) * bulge * (1.0 if flat == 2 else 0.5)
            local += Vector((rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1))) * jitter * rough
            v.co = m @ local
            v[self.rand] = r
            v[self.moss] = moss
            if ivy > 0:
                v[self.deform][0] = ivy
        self.count += 1

    def wall_frame(self, theta, radius, z):
        """Local frame on the wall: x out through the wall, y along it, z up."""
        return Matrix.Translation((radius * math.cos(theta), radius * math.sin(theta), z)) @ Matrix.Rotation(theta, 4, "Z")


def ivy_weight(theta, z):
    """Ivy climbs the shady back-right of the tower."""
    d = angdiff(theta, math.radians(25))
    reach = 2.6 + 1.8 * noise.noise(Vector((theta * 2.0, 0.5, 2.0)))
    if abs(d) > 0.95 or z > reach:
        return 0.0
    edge = min(1.0, (0.95 - abs(d)) * 3.0) * min(1.0, (reach - z) * 1.5)
    return max(0.0, edge)


def build_stones():
    st = Stones()
    # courses, shared inside and out
    courses = []
    z = -0.7
    while z < 7.0:
        h = rng.uniform(0.17, 0.33)
        courses.append((z, z + h))
        z += h
    gap = 0.03

    for face, radius, sign in (("out", R, 1.0), ("in", RI, -1.0)):
        circ = TAU * radius
        for ci, (za, zb) in enumerate(courses):
            widths = []
            while sum(widths) < circ:
                widths.append(rng.uniform(0.24, 0.62))
            k = circ / sum(widths)
            widths = [w * k for w in widths]
            theta = rng.uniform(0, TAU)
            for w in widths:
                ta, tb = theta, theta + w / radius
                theta = tb
                pieces = [(ta, tb)]
                for op in OPENINGS:
                    hw = op.halfwidth(za, zb)
                    if hw is None:
                        continue
                    nxt = []
                    for a, b in pieces:
                        sa = R * angdiff(a, op.theta)
                        sb = sa + R * (b - a)
                        if sb <= -hw or sa >= hw:
                            nxt.append((a, b))
                            continue
                        if sa < -hw:
                            nxt.append((a, a + (-hw - sa) / R))
                        if sb > hw:
                            nxt.append((b - (sb - hw) / R, b))
                    pieces = nxt
                for a, b in pieces:
                    if (b - a) * radius < 0.12:
                        continue
                    tc = (a + b) / 2
                    top = top_height(tc)
                    # stones near the broken crown work loose and go missing
                    jag = top + rng.uniform(-0.25, 0.15)
                    if zb > jag:
                        continue
                    near_top = max(0.0, 1.0 - (jag - zb) / 0.9)
                    if rng.random() < 0.22 * near_top or rng.random() < 0.012:
                        continue
                    depth = rng.uniform(0.2, 0.32)
                    proud = rng.uniform(0.0, 0.035) + 0.03 * near_top
                    rc = radius + sign * (proud - depth / 2)
                    loosen = 0.022 + 0.08 * near_top
                    m = st.wall_frame(tc, rc, (za + zb) / 2) @ Euler(
                        (rng.uniform(-1, 1) * loosen, rng.uniform(-1, 1) * loosen * 0.6, rng.uniform(-1, 1) * loosen * 0.8)
                    ).to_matrix().to_4x4()
                    size = (depth, (b - a) * radius - gap, (zb - za) - gap)
                    if size[2] > 0.24 and size[1] < 0.5 and rng.random() < 0.18:
                        # two little fill stones instead of one
                        hh = (zb - za) / 2
                        for zz in (za + hh / 2, za + hh * 1.5):
                            mm = st.wall_frame(tc, rc, zz) @ Euler((0, 0, rng.uniform(-1, 1) * loosen)).to_matrix().to_4x4()
                            st.box(mm, (depth, size[1] * rng.uniform(0.8, 1.0), hh - gap), jitter=0.03, moss=min(1.0, moss + 0.2), ivy=0.0)
                        continue
                    # moss loves the lowest courses, the crown and the north
                    north = max(0.0, math.sin(tc - SUN_AZ + math.pi / 2))
                    moss = 0.25 * rng.random() + 0.5 * near_top + 0.35 * max(0.0, 1.0 - (za + 0.3)) + 0.2 * north
                    ivy = ivy_weight(tc, za) if face == "out" else 0.0
                    st.box(m, size, jitter=0.03, moss=min(1.0, moss), ivy=ivy, rough=1.0 + near_top)

    # dressed stones round each opening, right through the wall
    for op in OPENINGS:
        mid = R - T / 2
        n = max(5, int(round(math.pi * (op.r + op.ring / 2) / 0.24)))
        if n % 2 == 0:
            n += 1
        for k in range(n):
            a = math.pi * (k + 0.5) / n
            rm = op.r + op.ring / 2
            s = rm * math.cos(a)
            zc = op.zs + rm * math.sin(a)
            if zc > top_height(op.theta + s / R) - 0.1:
                continue
            chord = math.pi * rm / n - 0.02
            m = st.wall_frame(op.theta + s / R, mid, zc) @ Matrix.Rotation(a - math.pi / 2, 4, "X")
            st.box(m, (T + 0.04, chord, op.ring), jitter=0.012, moss=0.3)
        # jambs: alternating long and short quoins
        if op.quoins:
            for side in (-1, 1):
                z = op.z0
                i = 0
                while z < op.zs - 0.05:
                    h = min(rng.uniform(0.26, 0.36), op.zs - z)
                    L = op.pad - 0.03 - (0.1 if (i + (side > 0)) % 2 else 0.0)
                    s = side * (op.r + L / 2)
                    m = st.wall_frame(op.theta + s / R, mid, z + h / 2)
                    st.box(m, (T + 0.04, L - 0.02, h - 0.02), jitter=0.012, moss=0.2 if z > op.z0 + 0.4 else 0.6)
                    z += h
                    i += 1
        if op.sill:
            m = st.wall_frame(op.theta, mid + 0.06, op.z0 - 0.06)
            st.box(m, (T + 0.16, op.w + 0.4, 0.12), jitter=0.01, moss=0.7)
    door = OPENINGS[0]
    m = st.wall_frame(door.theta, R - T / 2, door.z0 - 0.04)
    st.box(m, (T + 0.1, door.w + 0.1, 0.1), jitter=0.01, moss=0.8)

    # fallen stones spilled down the slope from the collapse, and a few inside
    for i in range(60):
        if i < 44:
            a = COLLAPSE + rng.gauss(0, 0.32)
            rr = R + abs(rng.gauss(0, 1.5)) + 0.25
        else:
            a = rng.uniform(0, TAU)
            rr = rng.uniform(0.2, RI - 0.3)
        x, y = rr * math.cos(a), rr * math.sin(a)
        size = (rng.uniform(0.16, 0.3), rng.uniform(0.2, 0.45), rng.uniform(0.14, 0.26))
        sink = size[2] * rng.uniform(0.3, 0.6)
        m = Matrix.Translation((x, y, ground(x, y) + size[2] / 2 - sink)) @ Euler(
            (rng.uniform(-0.35, 0.35), rng.uniform(-0.35, 0.35), rng.uniform(0, TAU))
        ).to_matrix().to_4x4()
        st.box(m, size, jitter=0.05, moss=rng.uniform(0.2, 0.7))

    me = bpy.data.meshes.new("tower_stones")
    st.bm.to_mesh(me)
    st.bm.free()
    ob = bpy.data.objects.new("tower_stones", me)
    ob.vertex_groups.new(name="ivy")
    scene.collection.objects.link(ob)
    bev = ob.modifiers.new("chisel", "BEVEL")
    bev.width = 0.05
    bev.segments = 3
    bev.limit_method = "ANGLE"
    bev.harden_normals = False
    for p in me.polygons:
        p.use_smooth = True
    print(f"  {st.count} stones")
    return ob


# ---------------------------------------------------------------------------
# The rubble core the facing stones are laid against
# ---------------------------------------------------------------------------
def build_core():
    bm = bmesh.new()
    top_layer = bm.verts.layers.deform.verify()
    M = 220
    ro, ri = R - 0.13, RI + 0.13
    rings = []
    for i in range(M):
        th = TAU * i / M
        ht = top_height(th) - 0.75
        c, s = math.cos(th), math.sin(th)
        prof = [(ro, -0.8), (ro, ht)]
        for j in range(1, 5):
            f = j / 5
            rr = ro + (ri - ro) * f
            bump = 0.12 * math.sin(math.pi * f) + 0.06 * noise.noise(Vector((c * 4, s * 4, f * 3)))
            prof.append((rr, ht + bump))
        prof += [(ri, ht), (ri, -0.8)]
        ring = []
        for k, (rr, z) in enumerate(prof):
            v = bm.verts.new((rr * c, rr * s, z))
            if 1 <= k <= len(prof) - 2:
                v[top_layer][0] = 1.0 if 2 <= k <= len(prof) - 3 else 0.5
            ring.append(v)
        rings.append(ring)
    P = len(rings[0])
    for i in range(M):
        a, b = rings[i], rings[(i + 1) % M]
        for k in range(P):
            k2 = (k + 1) % P
            bm.faces.new((a[k], b[k], b[k2], a[k2]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new("tower_core")
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new("tower_core", me)
    ob.vertex_groups.new(name="top")
    scene.collection.objects.link(ob)

    # cut the openings through it
    bm = bmesh.new()
    for op in OPENINGS:
        prof = [(-op.r, op.z0 - (0.1 if op.sill else 0.5)), (op.r, op.z0 - (0.1 if op.sill else 0.5))]
        for k in range(17):
            a = math.pi * k / 16
            prof.append((op.r * math.cos(a), op.zs + op.r * math.sin(a)))
        rings = []
        for rr in (RI - 0.4, R + 0.4):
            rings.append([bm.verts.new((rr * math.cos(op.theta + s / R), rr * math.sin(op.theta + s / R), z)) for s, z in prof])
        n = len(prof)
        bm.faces.new(rings[0])
        bm.faces.new(list(reversed(rings[1])))
        for k in range(n):
            k2 = (k + 1) % n
            bm.faces.new((rings[0][k], rings[1][k], rings[1][k2], rings[0][k2]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    cme = bpy.data.meshes.new("openings")
    bm.to_mesh(cme)
    bm.free()
    cutter = bpy.data.objects.new("openings", cme)
    scene.collection.objects.link(cutter)
    cutter.hide_render = True
    cutter.hide_viewport = True
    boo = ob.modifiers.new("openings", "BOOLEAN")
    boo.operation = "DIFFERENCE"
    boo.solver = "EXACT"
    boo.object = cutter
    return ob


# ---------------------------------------------------------------------------
# Materials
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


def haze(t, shader, colour=(0.50, 0.53, 0.56), dist=170.0, strength=1.0):
    """Cheap aerial perspective: fade to a lit haze with distance from the camera."""
    cam = t.n("ShaderNodeCameraData")
    f = t.math("MULTIPLY", cam.outputs["View Distance"], -1.0 / dist)
    f = t.math("EXPONENT", f)
    f = t.math("SUBTRACT", 1.0, f, clamp=True)
    f = t.math("MULTIPLY", f, 0.75)
    em = t.i("ShaderNodeEmission", {"Color": (*colour, 1.0), "Strength": strength})
    mx = t.n("ShaderNodeMixShader")
    t.link(f, mx.inputs[0])
    t.link(shader, mx.inputs[1])
    t.link(em.outputs[0], mx.inputs[2])
    return mx.outputs[0]


def stone_material(name, tones, moss_bias=0.0, scale=1.0):
    mat = bpy.data.materials.new(name)
    t = NT(mat)
    tc = t.n("ShaderNodeTexCoord")
    geo = t.n("ShaderNodeNewGeometry")
    pos = tc.outputs["Object"]
    rand = t.n("ShaderNodeAttribute", attribute_name="rand", attribute_type="GEOMETRY")
    mossattr = t.n("ShaderNodeAttribute", attribute_name="moss", attribute_type="GEOMETRY")

    # -- stone: a warm limestone, block by block a little different
    base = t.ramp(rand.outputs["Fac"], tones)
    grain = t.noise(pos, 3.5 * scale, detail=8, rough=0.6)
    base = t.mix(t.maprange(grain, 0.3, 0.7, 0.0, 1.0), t.mix(1.0, base, (0.78, 0.76, 0.74), "MULTIPLY"),
                 t.mix(1.0, base, (1.1, 1.06, 1.0), "MULTIPLY"))
    # streaks of weather running down the face
    streak_vec = t.n("ShaderNodeMapping")
    streak_vec.inputs["Scale"].default_value = (5.0, 5.0, 0.6)
    t.link(pos, streak_vec.inputs["Vector"])
    streak = t.noise(streak_vec.outputs[0], 2.2, detail=3)
    base = t.mix(t.maprange(streak, 0.5, 0.75, 0.0, 0.35), base, (0.20, 0.19, 0.17), "MULTIPLY")
    # pale lichen rosettes
    vor = t.i("ShaderNodeTexVoronoi", {"Scale": 9.0 * scale, "Randomness": 1.0})
    t.link(pos, vor.inputs["Vector"])
    lich_n = t.noise(pos, 1.4, detail=2)
    lichen = t.math("MULTIPLY", t.maprange(vor.outputs["Distance"], 0.16, 0.08), t.maprange(lich_n, 0.48, 0.62))
    base = t.mix(t.math("MULTIPLY", lichen, 0.75), base, (0.78, 0.74, 0.55))

    # -- moss: on what faces up, in the cracks, low down and on loose old stones
    up = t.n("ShaderNodeSeparateXYZ")
    t.link(geo.outputs["Normal"], up.inputs[0])
    upness = t.maprange(up.outputs["Z"], 0.05, 0.75)
    ao = t.i("ShaderNodeAmbientOcclusion", {"Distance": 0.25}, samples=8)
    crev = t.maprange(ao.outputs["AO"], 0.85, 0.45)
    zpos = t.n("ShaderNodeSeparateXYZ")
    t.link(geo.outputs["Position"], zpos.inputs[0])
    low = t.maprange(zpos.outputs["Z"], 1.4, 0.0)
    patch = t.noise(geo.outputs["Position"], 0.9, detail=5, rough=0.6)
    shady = t.n("ShaderNodeVectorMath", operation="DOT_PRODUCT")
    t.link(geo.outputs["Normal"], shady.inputs[0])
    shady.inputs[1].default_value = (-math.cos(SUN_AZ), -math.sin(SUN_AZ), 0.0)
    m = t.math("MULTIPLY", upness, 0.9)
    m = t.math("ADD", m, t.math("MULTIPLY", crev, 0.5))
    m = t.math("ADD", m, t.math("MULTIPLY", low, 0.45))
    m = t.math("ADD", m, t.math("MULTIPLY", mossattr.outputs["Fac"], 0.5))
    m = t.math("ADD", m, t.math("MULTIPLY", t.math("MAXIMUM", shady.outputs["Value"], 0.0), 0.3))
    m = t.math("ADD", m, t.math("MULTIPLY", t.math("SUBTRACT", patch, 0.5), 2.2))
    m = t.math("ADD", m, t.math("MULTIPLY", t.math("SUBTRACT", streak, 0.45), 0.9))
    m = t.math("ADD", m, moss_bias)
    fine = t.noise(pos, 38.0, detail=3, rough=0.7)
    m = t.math("ADD", m, t.math("MULTIPLY", t.math("SUBTRACT", fine, 0.5), 0.5))
    mossmask = t.maprange(m, 0.47, 0.6)

    mcol_n = t.noise(pos, 5.0, detail=4)
    mosscol = t.ramp(mcol_n, [(0.0, (0.03, 0.08, 0.01)), (0.4, (0.075, 0.165, 0.015)), (0.7, (0.16, 0.26, 0.03)), (1.0, (0.30, 0.34, 0.05))])
    # moss thinning at its edges shows a yellower fringe
    fringe = t.math("MULTIPLY", t.maprange(m, 0.45, 0.51), t.maprange(m, 0.59, 0.51))
    mosscol = t.mix(t.math("MULTIPLY", fringe, 0.5), mosscol, (0.30, 0.30, 0.08))
    col = t.mix(mossmask, base, mosscol)

    bsdf = t.i("ShaderNodeBsdfPrincipled", {"Roughness": 0.88, "Specular IOR Level": 0.3})
    t.link(col, bsdf.inputs["Base Color"])
    rough = t.math("ADD", 0.86, t.math("MULTIPLY", mossmask, 0.14))
    t.link(rough, bsdf.inputs["Roughness"])
    t.link(t.math("MULTIPLY", mossmask, 0.3), bsdf.inputs["Sheen Weight"])
    bsdf.inputs["Sheen Roughness"].default_value = 0.6
    bsdf.inputs["Sheen Tint"].default_value = (0.35, 0.6, 0.12, 1.0)

    # bump: pitted stone, cushiony moss raised above it
    pits = t.noise(pos, 14.0 * scale, detail=6, rough=0.65)
    h = t.math("ADD", t.math("MULTIPLY", pits, 0.6), t.math("MULTIPLY", grain, 0.4))
    mossh = t.math("MULTIPLY", mossmask, t.math("ADD", 0.6, t.math("MULTIPLY", fine, 0.8)))
    h = t.math("ADD", h, t.math("MULTIPLY", mossh, 1.6))
    bump = t.i("ShaderNodeBump", {"Strength": 0.35, "Distance": 0.012})
    t.link(h, bump.inputs["Height"])
    t.link(bump.outputs["Normal"], bsdf.inputs["Normal"])
    t.out(bsdf.outputs[0])
    return mat


def grass_material():
    mat = bpy.data.materials.new("grass")
    t = NT(mat)
    hi = t.n("ShaderNodeHairInfo")
    tone = t.ramp(hi.outputs["Random"], [(0.0, (0.07, 0.21, 0.02)), (0.5, (0.15, 0.33, 0.03)), (0.85, (0.30, 0.40, 0.05)), (1.0, (0.50, 0.44, 0.14))])
    shade = t.maprange(hi.outputs["Intercept"], 0.0, 1.0, 0.5, 1.0)
    col = t.mix(1.0, tone, (1, 1, 1), "MULTIPLY")
    col = t.mix(t.math("SUBTRACT", 1.0, shade), col, (0.02, 0.05, 0.01))
    bsdf = t.i("ShaderNodeBsdfPrincipled", {"Roughness": 0.55, "Specular IOR Level": 0.35})
    t.link(col, bsdf.inputs["Base Color"])
    # sunlight glows through the blades
    trans = t.i("ShaderNodeBsdfTranslucent")
    t.link(t.mix(1.0, col, (1.6, 1.8, 0.8), "MULTIPLY"), trans.inputs["Color"])
    mx = t.n("ShaderNodeMixShader")
    mx.inputs[0].default_value = 0.3
    t.link(bsdf.outputs[0], mx.inputs[1])
    t.link(trans.outputs[0], mx.inputs[2])
    t.out(mx.outputs[0])
    return mat


def ground_material():
    mat = bpy.data.materials.new("meadow")
    t = NT(mat)
    geo = t.n("ShaderNodeNewGeometry")
    p = geo.outputs["Position"]
    n1 = t.noise(p, 0.12, detail=5)
    n2 = t.noise(p, 1.3, detail=6)
    col = t.ramp(n1, [(0.3, (0.05, 0.14, 0.012)), (0.55, (0.11, 0.24, 0.02)), (0.75, (0.26, 0.31, 0.05))])
    col = t.mix(t.maprange(n2, 0.35, 0.65, 0.0, 0.5), col, (0.04, 0.09, 0.01))
    # bare trodden earth at the foot of the tower and through the door
    r = t.n("ShaderNodeVectorMath", operation="LENGTH")
    t.link(p, r.inputs[0])
    dirt = t.math("MULTIPLY", t.maprange(r.outputs["Value"], R + 1.2, R - 0.1), t.maprange(n2, 0.35, 0.6))
    col = t.mix(dirt, col, (0.16, 0.12, 0.07))
    worn = t.n("ShaderNodeAttribute", attribute_name="path", attribute_type="GEOMETRY")
    wmask = t.maprange(t.math("ADD", worn.outputs["Fac"], t.math("MULTIPLY", t.math("SUBTRACT", n2, 0.5), 0.6)), 0.3, 0.6)
    col = t.mix(wmask, col, t.ramp(n2, [(0.3, (0.14, 0.10, 0.06)), (0.7, (0.24, 0.18, 0.11))]))
    bsdf = t.i("ShaderNodeBsdfPrincipled", {"Roughness": 0.95, "Specular IOR Level": 0.2})
    t.link(col, bsdf.inputs["Base Color"])
    bump = t.i("ShaderNodeBump", {"Strength": 0.4, "Distance": 0.05})
    t.link(n2, bump.inputs["Height"])
    t.link(bump.outputs["Normal"], bsdf.inputs["Normal"])
    t.out(haze(t, bsdf.outputs[0]))
    return mat


def leaf_material(name, a, b, far=False):
    mat = bpy.data.materials.new(name)
    t = NT(mat)
    oi = t.n("ShaderNodeObjectInfo")
    pi = t.n("ShaderNodeParticleInfo")
    rnd = t.math("FRACT", t.math("MULTIPLY", t.math("ADD", oi.outputs["Random"], pi.outputs["Index"]), 0.618))
    col = t.mix(rnd, a, b)
    bsdf = t.i("ShaderNodeBsdfPrincipled", {"Roughness": 0.6, "Specular IOR Level": 0.4})
    t.link(col, bsdf.inputs["Base Color"])
    trans = t.i("ShaderNodeBsdfTranslucent")
    t.link(t.mix(1.0, col, (1.5, 1.7, 0.7), "MULTIPLY"), trans.inputs["Color"])
    mx = t.n("ShaderNodeMixShader")
    mx.inputs[0].default_value = 0.35
    t.link(bsdf.outputs[0], mx.inputs[1])
    t.link(trans.outputs[0], mx.inputs[2])
    sh = mx.outputs[0]
    if far:
        sh = haze(t, sh, dist=85.0)
    t.out(sh)
    return mat


def flat_material(name, colour, rough=0.8, far=False):
    mat = bpy.data.materials.new(name)
    t = NT(mat)
    bsdf = t.i("ShaderNodeBsdfPrincipled", {"Base Color": (*colour, 1.0), "Roughness": rough})
    sh = bsdf.outputs[0]
    if far:
        sh = haze(t, sh, dist=85.0)
    t.out(sh)
    return mat


# ---------------------------------------------------------------------------
# Ground, grass, flowers
# ---------------------------------------------------------------------------
PATH = [(6.5, -40), (4.6, -26), (2.4, -16), (0.6, -9), (-0.35, -5), (-0.58, -2.6), (-0.3, -0.8)]


def path_amount(x, y):
    """How worn the footpath to the door is here, 0..1."""
    best = 1e9
    for (ax, ay), (bx, by) in zip(PATH, PATH[1:]):
        dx, dy = bx - ax, by - ay
        t = max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy)))
        best = min(best, math.hypot(x - ax - t * dx, y - ay - t * dy))
    width = 0.32 + 0.12 * noise.noise(Vector((x * 0.7, y * 0.7, 3.0)))
    return max(0.0, min(1.0, (width - best) / 0.22 + 0.5))


def build_ground():
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=420, y_segments=420, size=210)
    gl = bm.verts.layers.deform.verify()
    pl = bm.verts.layers.float.new("path")
    for v in bm.verts:
        x, y = v.co.x, v.co.y
        # pack resolution near the tower
        k = math.hypot(x, y) / 210.0
        f = 0.25 + 0.75 * k
        x, y = x * f, y * f
        v.co = Vector((x, y, ground(x, y)))
        r = math.hypot(x, y)
        w = max(0.0, min(1.0, (30.0 - r) / 10.0))
        # keep grass out of the thick wall, thin it round the foot
        if RI + 0.05 < r < R + 0.05:
            w = 0.0
        if r < R + 0.6:
            w *= 0.5
        worn = path_amount(x, y)
        v[pl] = worn
        v[gl][0] = w * (1.0 - 0.92 * worn)
    me = bpy.data.meshes.new("meadow")
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    ob = bpy.data.objects.new("meadow", me)
    ob.vertex_groups.new(name="grass")
    scene.collection.objects.link(ob)
    return ob


def hair(ob, name, count, length, material, group, children=0, radius=0.004, instance=None, size=1.0, rand_size=0.5, rot="NONE", phase_rand=0.0, rot_rand=0.0, seed=0):
    mod = ob.modifiers.new(name, "PARTICLE_SYSTEM")
    ps = mod.particle_system
    ps.vertex_group_density = group
    ps.seed = seed
    part = ps.settings
    part.name = name
    part.type = "HAIR"
    part.count = count
    part.hair_length = length if instance is None else 1.0
    part.use_advanced_hair = instance is not None
    part.emit_from = "FACE"
    part.distribution = "RAND"
    part.use_emit_random = True
    if instance is not None:
        part.render_type = "OBJECT"
        part.instance_object = instance
        part.particle_size = size
        part.size_random = rand_size
        part.use_rotations = True
        part.rotation_mode = rot
        part.phase_factor_random = phase_rand
        part.rotation_factor_random = rot_rand
        part.use_rotation_instance = False
    else:
        part.render_type = "PATH"
        part.material_slot = material
        part.radius_scale = radius
        part.root_radius = 1.0
        part.tip_radius = 0.0
        part.use_close_tip = True
        if children:
            part.child_type = "INTERPOLATED"
            part.child_percent = 2
            part.rendered_child_count = children
            part.child_radius = 0.12
            part.child_length = 1.0
            part.child_length_threshold = 0.55
            part.roughness_endpoint = 0.06
            part.roughness_1 = 0.03
            part.roughness_1_size = 1.0
            part.clump_factor = -0.1
        part.brownian_factor = 0.0
    return ps


def leaf_object(name, mat, length=0.1, width=0.06, along_x=True, lift=0.0):
    """A small pointed leaf: its blade lies along +X so particles can aim it."""
    bm = bmesh.new()
    pts = [(0, 0), (length * 0.35, width / 2), (length * 0.75, width * 0.35), (length, 0), (length * 0.75, -width * 0.35), (length * 0.35, -width / 2)]
    vs = [bm.verts.new((x, y, lift + 0.15 * x * x / max(length, 1e-3))) for x, y in pts]
    bm.faces.new(vs)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    ob.data.materials.append(mat)
    scene.collection.objects.link(ob)
    ob.location = (0, 0, -100)
    ob.hide_render = False
    return ob


def flower_object(name, petal, centre, height):
    bm = bmesh.new()
    # stem
    bmesh.ops.create_cone(bm, cap_ends=False, segments=4, radius1=0.003, radius2=0.002, depth=height,
                          matrix=Matrix.Translation((0, 0, height / 2)))
    nstem = len(bm.faces)
    # head: a flat disc of petals with a dome middle
    ring = bmesh.ops.create_circle(bm, cap_ends=True, segments=10, radius=0.035, matrix=Matrix.Translation((0, 0, height)))
    nhead = len(bm.faces)
    bmesh.ops.create_uvsphere(bm, u_segments=6, v_segments=4, radius=0.012, matrix=Matrix.Translation((0, 0, height + 0.004)))
    for i, f in enumerate(bm.faces):
        f.material_index = 0 if i < nstem else (1 if i < nhead else 2)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    for m in (STEM, petal, centre):
        ob.data.materials.append(m)
    scene.collection.objects.link(ob)
    ob.location = (0, 0, -100)
    return ob


# ---------------------------------------------------------------------------
# A hawthorn beside the tower, and woods on the far hills
# ---------------------------------------------------------------------------
def build_tree(base, leaf_mat, bark_mat, canopy_mat, scale=1.0, seed=3, leaves=True, haze_far=False):
    r = random.Random(seed)
    curve = bpy.data.curves.new("tree", "CURVE")
    curve.dimensions = "3D"
    curve.bevel_depth = 0.13 * scale
    curve.bevel_resolution = 3
    curve.use_fill_caps = True
    ends = []

    def limb(start, direction, length, radius, depth):
        pts = [start]
        p = start.copy()
        d = direction.normalized()
        for k in range(4):
            d = (d + Vector((r.uniform(-0.3, 0.3) + 0.12, r.uniform(-0.3, 0.3), r.uniform(-0.12, 0.12)))).normalized()
            p = p + d * length / 4
            pts.append(p.copy())
        sp = curve.splines.new("NURBS")
        sp.points.add(len(pts) - 1)
        for i, q in enumerate(pts):
            sp.points[i].co = (*q, 1)
            sp.points[i].radius = radius * (1.0 - 0.75 * i / (len(pts) - 1))
        sp.use_endpoint_u = True
        sp.order_u = 3
        if depth > 0:
            for _ in range(r.choice((2, 3, 3))):
                i = r.randint(2, len(pts) - 1)
                nd = (d * 0.6 + Vector((r.uniform(-1, 1), r.uniform(-1, 1), r.uniform(-0.05, 0.5)))).normalized()
                limb(pts[i], nd, length * r.uniform(0.55, 0.75), radius * 0.6, depth - 1)
        else:
            ends.append(pts[-1])

    limb(Vector(base) - Vector((0, 0, 0.2)), Vector((0.35, 0.05, 1.0)), 2.2 * scale, 1.0, 3)
    tree = bpy.data.objects.new("tree", curve)
    tree.data.materials.append(bark_mat)
    scene.collection.objects.link(tree)

    # canopy: lumpy blobs at the branch ends, clothed in leaves
    bm = bmesh.new()
    for e in ends:
        rad = r.uniform(0.4, 0.68) * scale
        bmesh.ops.create_icosphere(bm, subdivisions=3, radius=rad,
                                   matrix=Matrix.Translation(e + Vector((0, 0, rad * 0.3))) @ Matrix.Diagonal((1.15, 1.15, 0.62, 1.0)))
    for v in bm.verts:
        v.co += v.normal * 0.22 * scale * noise.noise(v.co * 1.7 / scale + Vector((seed, 0, 0)))
    me = bpy.data.meshes.new("canopy")
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    can = bpy.data.objects.new("canopy", me)
    can.data.materials.append(canopy_mat)
    scene.collection.objects.link(can)
    if leaves:
        can.vertex_groups.new(name="all").add(list(range(len(me.vertices))), 1.0, "REPLACE")
        ps = hair(can, "leaves", int(2600 * len(ends) * scale), 0.1, None, "all", instance=leaf_mat_obj(leaf_mat),
                  size=1.0, rand_size=0.5, rot="NOR", phase_rand=2.0, rot_rand=1.0, seed=seed)
        ps.settings.emit_from = "VOLUME"
        can.show_instancer_for_render = False
    return tree, can


_leaf_cache = {}


def leaf_mat_obj(mat):
    if mat.name not in _leaf_cache:
        _leaf_cache[mat.name] = leaf_object("leaf_" + mat.name, mat, length=0.13, width=0.08)
    return _leaf_cache[mat.name]


def far_woods(mat_dark):
    """Blobby copses of trees on the far rises, softened by the haze."""
    bm = bmesh.new()
    r = random.Random(42)
    for _ in range(90):
        a = r.uniform(0, TAU)
        d = r.uniform(60, 190)
        # nothing between the camera and the tower
        if abs(angdiff(a, math.radians(-90))) < 0.25 and d < 70:
            continue
        cx, cy = d * math.cos(a), d * math.sin(a)
        for _ in range(r.randint(3, 12)):
            x, y = cx + r.gauss(0, 7), cy + r.gauss(0, 4)
            s = r.uniform(1.6, 3.4)
            bmesh.ops.create_icosphere(bm, subdivisions=3, radius=s,
                                       matrix=Matrix.Translation((x, y, ground(x, y) + s * 1.3)) @ Matrix.Diagonal((0.85, 0.85, 1.25, 1)))
    for v in bm.verts:
        v.co += v.normal * (0.7 * noise.noise(v.co * 0.5) + 0.3 * noise.noise(v.co * 1.6))
    me = bpy.data.meshes.new("woods")
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    ob = bpy.data.objects.new("woods", me)
    ob.data.materials.append(mat_dark)
    scene.collection.objects.link(ob)
    if GRASS:
        # big soft leaves break up the blobby outlines
        ob.vertex_groups.new(name="all").add(list(range(len(me.vertices))), 1.0, "REPLACE")
        leaf = leaf_object("far_leaf", leaf_material("far_leaves", (0.05, 0.11, 0.035), (0.10, 0.16, 0.05), far=True), length=0.13, width=0.09)
        hair(ob, "far_leaves", 70000, 1.0, None, "all", instance=leaf, size=6.0, rand_size=0.5, rot="NOR", phase_rand=2.0, rot_rand=0.8, seed=9)


# ---------------------------------------------------------------------------
# Light and sky
# ---------------------------------------------------------------------------
def build_world():
    to_sun = Vector((math.cos(SUN_AZ) * math.cos(SUN_EL), math.sin(SUN_AZ) * math.cos(SUN_EL), math.sin(SUN_EL)))
    world = bpy.data.worlds.new("sky")
    scene.world = world
    t = NT(world)
    tc = t.n("ShaderNodeTexCoord")
    xyz = t.n("ShaderNodeSeparateXYZ")
    t.link(tc.outputs["Generated"], xyz.inputs[0])
    el = t.math("MAXIMUM", xyz.outputs["Z"], 0.0)
    sky = t.ramp(el, [(0.0, (0.95, 0.76, 0.52)), (0.05, (0.80, 0.78, 0.72)), (0.2, (0.40, 0.56, 0.86)), (0.65, (0.13, 0.30, 0.74))])
    # soft cumulus drifting low
    cv = t.n("ShaderNodeMapping")
    cv.inputs["Scale"].default_value = (1.0, 1.0, 3.2)
    t.link(tc.outputs["Generated"], cv.inputs["Vector"])
    cloud = t.noise(cv.outputs[0], 2.2, detail=7, rough=0.58, distortion=0.25)
    cmask = t.math("MULTIPLY", t.maprange(cloud, 0.52, 0.68), t.maprange(el, 0.03, 0.12))
    cmask = t.math("MULTIPLY", cmask, t.maprange(el, 0.55, 0.25))
    ccol = t.mix(t.maprange(cloud, 0.55, 0.8), (1.0, 0.86, 0.72), (1.0, 0.97, 0.92))
    sky = t.mix(t.math("MULTIPLY", cmask, 0.85), sky, ccol)
    # the glow round the sun
    dot = t.n("ShaderNodeVectorMath", operation="DOT_PRODUCT")
    t.link(tc.outputs["Generated"], dot.inputs[0])
    dot.inputs[1].default_value = to_sun
    glow = t.math("POWER", t.math("MAXIMUM", dot.outputs["Value"], 0.0), 12.0)
    sky = t.mix(t.math("MULTIPLY", glow, 0.7), sky, (1.0, 0.78, 0.5), "ADD")
    bg = t.i("ShaderNodeBackground", {"Strength": 0.5})
    t.link(sky, bg.inputs["Color"])
    o = t.n("ShaderNodeOutputWorld")
    t.link(bg.outputs[0], o.inputs["Surface"])

    sun_data = bpy.data.lights.new("sun", "SUN")
    sun_data.energy = 11.0
    sun_data.color = (1.0, 0.76, 0.50)
    sun_data.angle = math.radians(2.0)
    sun = bpy.data.objects.new("sun", sun_data)
    sun.rotation_euler = (-to_sun).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(sun)


VIEWS = {
    # (camera position, look at, focal length)
    "hero": ((4.4, -15.0, 0.8), (1.2, 0.0, 2.3), 34),
    "close": ((-1.4, -8.6, 1.3), (0.3, 0.0, 2.7), 30),
    "back": ((-9.0, 14.0, 2.4), (0.0, 0.0, 2.6), 40),
}


def add_camera(name, loc, at, lens):
    cd = bpy.data.cameras.new(name)
    cd.lens = lens
    cd.clip_end = 2000
    cd.dof.use_dof = True
    cd.dof.aperture_fstop = 5.6
    cam = bpy.data.objects.new(name, cd)
    gx, gy = loc[0], loc[1]
    cam.location = (gx, gy, ground(gx, gy) + loc[2])
    direction = Vector(at) - cam.location
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    cd.dof.focus_distance = direction.length
    scene.collection.objects.link(cam)
    return cam


# ---------------------------------------------------------------------------
# Build it all
# ---------------------------------------------------------------------------
STONE_TONES = [(0.0, (0.19, 0.17, 0.14)), (0.2, (0.29, 0.25, 0.185)), (0.4, (0.35, 0.30, 0.22)), (0.6, (0.25, 0.25, 0.235)), (0.8, (0.33, 0.27, 0.19)), (1.0, (0.23, 0.21, 0.18))]
CORE_TONES = [(0.0, (0.13, 0.12, 0.10)), (1.0, (0.19, 0.17, 0.14))]

stones = build_stones()
stones.data.materials.append(stone_material("mossy_stone", STONE_TONES))
core = build_core()
core.data.materials.append(stone_material("mossy_core", CORE_TONES, moss_bias=0.15, scale=2.0))

meadow = build_ground()
meadow.data.materials.append(ground_material())
GRASS_MAT = grass_material()
meadow.data.materials.append(GRASS_MAT)
STEM = flat_material("stem", (0.06, 0.16, 0.02))
daisy = flower_object("daisy", flat_material("petal_white", (0.9, 0.88, 0.82), 0.5), flat_material("eye_yellow", (0.9, 0.6, 0.05), 0.5), 0.24)
butter = flower_object("buttercup", flat_material("petal_yellow", (0.95, 0.72, 0.02), 0.35), flat_material("eye_gold", (0.8, 0.5, 0.02), 0.5), 0.28)
poppy = flower_object("poppy", flat_material("petal_red", (0.75, 0.06, 0.02), 0.45), flat_material("eye_dark", (0.03, 0.03, 0.02), 0.6), 0.36)

ivy_leaf = leaf_material("ivy", (0.04, 0.12, 0.02), (0.10, 0.22, 0.03))
haw_leaf = leaf_material("hawthorn", (0.10, 0.22, 0.03), (0.30, 0.38, 0.06))
bark = flat_material("bark", (0.10, 0.08, 0.06), 0.9)
canopy_dark = flat_material("canopy", (0.035, 0.08, 0.015), 0.9)
far_tree = flat_material("far_trees", (0.06, 0.12, 0.04), 0.9, far=True)

if GRASS:
    hair(meadow, "grass", 70000, 0.16, "grass", "grass", children=24, radius=0.0035, seed=1)
    hair(meadow, "daisies", 4500, 0.1, None, "grass", instance=daisy, size=1.0, rand_size=0.4, seed=2)
    hair(meadow, "buttercups", 3500, 0.1, None, "grass", instance=butter, size=1.0, rand_size=0.4, seed=3)
    hair(meadow, "poppies", 500, 0.1, None, "grass", instance=poppy, size=1.0, rand_size=0.3, seed=4)
    # tufts of grass along the broken top of the wall
    core.data.materials.append(GRASS_MAT)
    hair(core, "tufts", 2500, 0.2, "grass", "top", children=12, radius=0.004, seed=5)
    ivy_obj = leaf_object("ivy_leaf", ivy_leaf, length=0.09, width=0.08)
    hair(stones, "ivy", 9000, 0.05, None, "ivy", instance=ivy_obj, size=1.0, rand_size=0.45, rot="NOR", phase_rand=2.0, rot_rand=0.35, seed=6)
    # hair has to grow from the mesh as built, before it is bevelled or cut
    for ob in (stones, core):
        ob.modifiers.move(len(ob.modifiers) - 1, 0)

tx, ty = 6.8, 3.2
build_tree((tx, ty, ground(tx, ty)), haw_leaf, bark, canopy_dark, scale=1.0, seed=3, leaves=GRASS)
far_woods(far_tree)
build_world()
cams = {name: add_camera(name, *v) for name, v in VIEWS.items()}

# ---------------------------------------------------------------------------
# Render
# ---------------------------------------------------------------------------
scene.render.engine = "CYCLES"
cyc = scene.cycles
try:
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "METAL"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = True
    cyc.device = os.environ.get("TOWER_DEVICE", "GPU")
except Exception as e:  # noqa: BLE001
    print("  no GPU:", e)
cyc.samples = SAMPLES
cyc.use_denoising = True
cyc.max_bounces = 6
scene.render.resolution_x, scene.render.resolution_y = RES
scene.render.resolution_percentage = 100
scene.view_settings.view_transform = "AgX"
try:
    scene.view_settings.look = "AgX - Punchy"
except TypeError:
    pass
scene.view_settings.exposure = float(os.environ.get("TOWER_EXPOSURE", 0.0))
scene.render.image_settings.file_format = "PNG"

bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, "tower.blend"))

for name, cam in cams.items():
    if ONLY_CAM and name not in ONLY_CAM.split(","):
        continue
    scene.camera = cam
    scene.render.filepath = os.path.join(OUT, f"tower_{name}.png")
    print("  rendering", name, "on", cyc.device)
    try:
        bpy.ops.render.render(write_still=True)
    except RuntimeError as e:
        print("  GPU render failed, using the CPU:", str(e)[:120])
        cyc.device = "CPU"
        bpy.ops.render.render(write_still=True)
