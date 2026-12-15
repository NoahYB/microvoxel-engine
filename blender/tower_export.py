"""Bake the ruined tower into a game asset.

blender -b out/tower/tower.blend -P blender/tower_export.py -- game/assets/tower blender/assets

Takes the stones and rubble core (and the ivy, made real) from the scene
tower.py built, bakes the procedural mossy-stone shader to an albedo and a
normal map on one UV atlas, and writes:

  <glb dir>/tower.glb               the model for the game (Y up, metres,
                                    origin on the ground at the door sill)
  <blend dir>/ruined_tower.blend    the same, marked as a Blender asset

Env: TOWER_TEX (atlas size, default 4096), TOWER_BAKE_SAMPLES (default 16).
"""
import os
import sys

import bpy
from mathutils import Matrix, Vector

argv = sys.argv[sys.argv.index("--") + 1:]
GLB_DIR = os.path.abspath(argv[0])
BLEND_DIR = os.path.abspath(argv[1])
os.makedirs(GLB_DIR, exist_ok=True)
os.makedirs(BLEND_DIR, exist_ok=True)
TEX = int(os.environ.get("TOWER_TEX", 4096))
SAMPLES = int(os.environ.get("TOWER_BAKE_SAMPLES", 16))

scene = bpy.context.scene
dg = bpy.context.evaluated_depsgraph_get()
meadow = bpy.data.objects["meadow"]
stones = bpy.data.objects["tower_stones"]
core = bpy.data.objects["tower_core"]
ivy_src = bpy.data.objects.get("ivy_leaf")


def ground_at(x, y):
    """Height of the knoll under (x, y), from the scene's own ground."""
    origin = meadow.matrix_world.inverted() @ Vector((x, y, 100.0))
    hit, loc, *_ = meadow.ray_cast(origin, Vector((0, 0, -1)))
    return (meadow.matrix_world @ loc).z if hit else 0.0


# the door sill sits on the ground: that is where the asset's floor is
door_floor = ground_at(-0.57, -2.28)
print(f"  floor at z={door_floor:.3f}")

# ---------------------------------------------------------------------------
# Ivy: the leaf instances, made into one real mesh
# ---------------------------------------------------------------------------
ivy = None
if ivy_src is not None and "ivy" in stones.modifiers:
    import bmesh
    bm = bmesh.new()
    src = ivy_src.data
    for inst in dg.object_instances:
        if inst.is_instance and inst.object.original == ivy_src and inst.parent and inst.parent.original == stones:
            m = inst.matrix_world.copy()
            base = len(bm.verts)
            vs = [bm.verts.new(m @ v.co) for v in src.vertices]
            for p in src.polygons:
                bm.faces.new([vs[i] for i in p.vertices])
    me = bpy.data.meshes.new("ivy")
    bm.to_mesh(me)
    bm.free()
    ivy = bpy.data.objects.new("ivy", me)
    scene.collection.objects.link(ivy)
    mat = bpy.data.materials.new("ivy_leaves")
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.06, 0.15, 0.025, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.55
    mat.use_backface_culling = False
    ivy.data.materials.append(mat)
    print(f"  ivy: {len(me.polygons)} leaves")

# ---------------------------------------------------------------------------
# Stones and core: modifiers applied (lighter bevel), joined into one mesh
# ---------------------------------------------------------------------------
for ob, drop in ((stones, ("ivy",)), (core, ("tufts",))):
    for name in drop:
        if name in ob.modifiers:
            ob.modifiers.remove(ob.modifiers[name])
    # tufts of grass used a second material slot on the core
    if ob == core and len(ob.data.materials) > 1:
        ob.data.materials.pop(index=1)
if "chisel" in stones.modifiers:
    stones.modifiers["chisel"].segments = 2

bpy.ops.object.select_all(action="DESELECT")
for ob in (stones, core):
    ob.hide_set(False)
    ob.select_set(True)
bpy.context.view_layer.objects.active = stones
bpy.ops.object.convert(target="MESH")
bpy.ops.object.join()
tower = bpy.context.active_object
tower.name = tower.data.name = "ruined_tower"
print(f"  tower: {len(tower.data.polygons)} faces, materials {[m.name if m else None for m in tower.data.materials]}")
# drop empty material slots (faces on them go to the core's stone)
fallback = next(i for i, m in enumerate(tower.data.materials) if m and m.name.startswith("mossy_core"))
empty = [i for i, m in enumerate(tower.data.materials) if m is None]
for p in tower.data.polygons:
    if p.material_index in empty:
        p.material_index = fallback
for i in reversed(empty):
    for p in tower.data.polygons:
        if p.material_index > i:
            p.material_index -= 1
    tower.data.materials.pop(index=i)

# one atlas for both materials
bpy.ops.object.mode_set(mode="EDIT")
bpy.ops.mesh.select_all(action="SELECT")
bpy.ops.uv.smart_project(angle_limit=1.15, island_margin=0.0015, area_weight=0.0)
bpy.ops.uv.pack_islands(rotate=True, margin=0.0015)
bpy.ops.object.mode_set(mode="OBJECT")

# ---------------------------------------------------------------------------
# Bake: the stone and moss colour, and the chisel and moss relief
# ---------------------------------------------------------------------------
scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
scene.cycles.samples = SAMPLES
# nothing else may shadow or occlude the bake
for ob in scene.objects:
    if ob != tower:
        ob.hide_render = True


def bake(kind, colourspace, **kw):
    img = bpy.data.images.new(f"ruined_tower_{kind.lower()}", TEX, TEX, alpha=False, float_buffer=False)
    img.colorspace_settings.name = colourspace
    for mat in tower.data.materials:
        nt = mat.node_tree
        node = nt.nodes.get("bake_target") or nt.nodes.new("ShaderNodeTexImage")
        node.name = "bake_target"
        node.image = img
        nt.nodes.active = node
    bpy.ops.object.select_all(action="DESELECT")
    tower.select_set(True)
    bpy.context.view_layer.objects.active = tower
    bpy.ops.object.bake(type=kind, margin=6, margin_type="EXTEND", **kw)
    return img


bake_settings = scene.render.bake
bake_settings.use_pass_direct = False
bake_settings.use_pass_indirect = False
bake_settings.use_pass_color = True
albedo = bake("DIFFUSE", "sRGB", pass_filter={"COLOR"})
print("  baked albedo")
normal = bake("NORMAL", "Non-Color", normal_space="TANGENT")
print("  baked normals")

# swap the procedural shader for a plain one built on the baked maps
mat = bpy.data.materials.new("ruined_tower")
nt = mat.node_tree
bsdf = nt.nodes["Principled BSDF"]
bsdf.inputs["Roughness"].default_value = 0.9
bsdf.inputs["Specular IOR Level"].default_value = 0.3
tex = nt.nodes.new("ShaderNodeTexImage")
tex.image = albedo
nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
ntex = nt.nodes.new("ShaderNodeTexImage")
ntex.image = normal
nmap = nt.nodes.new("ShaderNodeNormalMap")
nt.links.new(ntex.outputs["Color"], nmap.inputs["Color"])
nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
tower.data.materials.clear()
tower.data.materials.append(mat)
for p in tower.data.polygons:
    p.material_index = 0
for img, name in ((albedo, "tower_albedo.png"), (normal, "tower_normal.png")):
    img.filepath_raw = os.path.join(BLEND_DIR, name)
    img.file_format = "PNG"
    img.save()

# ---------------------------------------------------------------------------
# Put the floor at the origin, parent the ivy, and write it out
# ---------------------------------------------------------------------------
parts = [tower] + ([ivy] if ivy else [])
for ob in parts:
    ob.data.transform(Matrix.Translation((0, 0, -door_floor)))
    ob.hide_render = False
if ivy:
    ivy.parent = tower

keep = set(parts)
for ob in list(scene.objects):
    if ob not in keep:
        bpy.data.objects.remove(ob, do_unlink=True)
bpy.ops.outliner.orphans_purge(do_recursive=True)

bpy.ops.object.select_all(action="DESELECT")
for ob in parts:
    ob.select_set(True)
bpy.ops.export_scene.gltf(
    filepath=os.path.join(GLB_DIR, "tower.glb"),
    export_format="GLB",
    use_selection=True,
    export_apply=True,
    export_yup=True,
    export_image_format="AUTO",
)

# the Blender asset: the tower (with its ivy) ready to drag in from the asset browser
tower.asset_mark()
tower.asset_data.description = "A small ruined round tower of mossy stone, with ivy. Origin on the ground at the door sill; the foundation runs 0.7 m below it."
for tag in ("ruin", "tower", "stone", "moss", "medieval"):
    tower.asset_data.tags.new(tag)
try:
    tower.asset_generate_preview()
except Exception as e:  # noqa: BLE001
    print("  no preview:", e)
bpy.ops.file.pack_all()
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(BLEND_DIR, "ruined_tower.blend"), compress=True)
print("  done")
