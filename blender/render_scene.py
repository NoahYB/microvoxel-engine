"""Headless Blender side: load the scene the Rust generator wrote and render it.

blender -b --factory-startup -P render_scene.py -- out/scene.json
"""
import json
import sys

import bpy
from mathutils import Vector

path = sys.argv[sys.argv.index("--") + 1]
with open(path) as f:
    S = json.load(f)

scene = bpy.context.scene
for ob in list(bpy.data.objects):
    bpy.data.objects.remove(ob, do_unlink=True)


# ---------------------------------------------------------------------------
# One shared "paint" material: vertex colour, broken up by brushy noise
# ---------------------------------------------------------------------------
def paint_material():
    m = bpy.data.materials.new("paint")
    nt = m.node_tree
    nt.nodes.clear()
    N, L = nt.nodes.new, nt.links.new

    out = N("ShaderNodeOutputMaterial")
    bsdf = N("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.92
    bsdf.inputs["Specular IOR Level"].default_value = 0.15
    L(bsdf.outputs["BSDF"], out.inputs["Surface"])

    vc = N("ShaderNodeVertexColor")
    vc.layer_name = "Col"

    coord = N("ShaderNodeTexCoord")
    # stretch the noise so it reads as horizontal dabs of paint
    mapping = N("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (1.0, 2.6, 2.6)
    L(coord.outputs["Object"], mapping.inputs["Vector"])
    noise = N("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 3.0
    noise.inputs["Detail"].default_value = 4.0
    noise.inputs["Roughness"].default_value = 0.6
    L(mapping.outputs["Vector"], noise.inputs["Vector"])

    rng = N("ShaderNodeMapRange")
    rng.inputs["From Min"].default_value = 0.3
    rng.inputs["From Max"].default_value = 0.7
    rng.inputs["To Min"].default_value = 0.88
    rng.inputs["To Max"].default_value = 1.1
    L(noise.outputs["Fac"], rng.inputs["Value"])

    mul = N("ShaderNodeVectorMath")
    mul.operation = "SCALE"
    L(vc.outputs["Color"], mul.inputs[0])
    L(rng.outputs["Result"], mul.inputs["Scale"])
    L(mul.outputs["Vector"], bsdf.inputs["Base Color"])

    bump = N("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.18
    bump.inputs["Distance"].default_value = 0.05
    L(noise.outputs["Fac"], bump.inputs["Height"])
    L(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return m


MAT = paint_material()


def build(o):
    v, c, faces = o["verts"], o["cols"], o["faces"]
    verts = [(v[i], v[i + 1], v[i + 2]) for i in range(0, len(v), 3)]
    me = bpy.data.meshes.new(o["name"])
    me.from_pydata(verts, [], faces)
    me.validate()
    attr = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
    rgba = []
    for i in range(0, len(c), 3):
        rgba += (c[i], c[i + 1], c[i + 2], 1.0)
    attr.data.foreach_set("color", rgba)
    me.materials.append(MAT)
    ob = bpy.data.objects.new(o["name"], me)
    ob.visible_camera = o["camera_visible"]
    scene.collection.objects.link(ob)
    return ob


for o in S["objects"]:
    build(o)
    print(f"  built {o['name']}: {len(o['faces'])} faces")

# ---------------------------------------------------------------------------
# Camera and sun
# ---------------------------------------------------------------------------
cd = bpy.data.cameras.new("cam")
cd.lens = S["camera"]["lens"]
cam = bpy.data.objects.new("cam", cd)
scene.collection.objects.link(cam)
cam.location = S["camera"]["loc"]
look = Vector(S["camera"]["target"]) - Vector(S["camera"]["loc"])
cam.rotation_euler = look.to_track_quat("-Z", "Y").to_euler()
scene.camera = cam

sd = bpy.data.lights.new("sun", "SUN")
sd.energy = S["sun"]["strength"]
sd.color = S["sun"]["color"]
sd.angle = S["sun"]["angle"] * 3.14159 / 180
sun = bpy.data.objects.new("sun", sd)
scene.collection.objects.link(sun)
sun.rotation_euler = Vector(S["sun"]["dir"]).to_track_quat("-Z", "Y").to_euler()

# ---------------------------------------------------------------------------
# World: painted cerulean sky with cumulus, seen exactly by the camera,
# dimmer when it lights the scene (gives the blue-lavender shadows)
# ---------------------------------------------------------------------------
sky = S["sky"]
world = bpy.data.worlds.new("sky")
scene.world = world
nt = world.node_tree
nt.nodes.clear()
N, L = nt.nodes.new, nt.links.new

coord = N("ShaderNodeTexCoord")
sep = N("ShaderNodeSeparateXYZ")
L(coord.outputs["Generated"], sep.inputs["Vector"])

# sky gradient on the view direction's z
ramp = N("ShaderNodeValToRGB")
cr = ramp.color_ramp
cr.elements[0].position = 0.0
cr.elements[0].color = (*sky["horizon"], 1)
cr.elements[1].position = 0.55
cr.elements[1].color = (*sky["top"], 1)
e = cr.elements.new(0.16)
e.color = (*sky["mid"], 1)
L(sep.outputs["Z"], ramp.inputs["Fac"])

# project direction onto a cloud layer: (x/z, y/z)
zc = N("ShaderNodeMath")
zc.operation = "MAXIMUM"
zc.inputs[1].default_value = 0.04
L(sep.outputs["Z"], zc.inputs[0])
px = N("ShaderNodeMath")
px.operation = "DIVIDE"
L(sep.outputs["X"], px.inputs[0])
L(zc.outputs["Value"], px.inputs[1])
py = N("ShaderNodeMath")
py.operation = "DIVIDE"
L(sep.outputs["Y"], py.inputs[0])
L(zc.outputs["Value"], py.inputs[1])
comb = N("ShaderNodeCombineXYZ")
L(px.outputs["Value"], comb.inputs["X"])
L(py.outputs["Value"], comb.inputs["Y"])
comb.inputs["Z"].default_value = float(sky["seed"])

cn = N("ShaderNodeTexNoise")
cn.inputs["Scale"].default_value = 0.55
cn.inputs["Detail"].default_value = 3.0
cn.inputs["Roughness"].default_value = 0.62
cn.inputs["Distortion"].default_value = 0.25
L(comb.outputs["Vector"], cn.inputs["Vector"])

cmask = N("ShaderNodeValToRGB")
cmask.color_ramp.elements[0].position = 0.55
cmask.color_ramp.elements[1].position = 0.6
L(cn.outputs["Fac"], cmask.inputs["Fac"])

# fade clouds out near the horizon and straight up
fade = N("ShaderNodeMapRange")
fade.inputs["From Min"].default_value = 0.1
fade.inputs["From Max"].default_value = 0.25
L(sep.outputs["Z"], fade.inputs["Value"])
cm = N("ShaderNodeMath")
cm.operation = "MULTIPLY"
L(cmask.outputs["Color"], cm.inputs[0])
L(fade.outputs["Result"], cm.inputs[1])

# cloud colour: warm white with greyer undersides (lower noise = shade)
cshade = N("ShaderNodeValToRGB")
cshade.color_ramp.elements[0].position = 0.52
cshade.color_ramp.elements[0].color = (*sky["cloud_shade"], 1)
cshade.color_ramp.elements[1].position = 0.68
cshade.color_ramp.elements[1].color = (*sky["cloud"], 1)
L(cn.outputs["Fac"], cshade.inputs["Fac"])

skymix = N("ShaderNodeMix")
skymix.data_type = "RGBA"
L(cm.outputs["Value"], skymix.inputs["Factor"])
L(ramp.outputs["Color"], skymix.inputs[6])
L(cshade.outputs["Color"], skymix.inputs[7])

lp = N("ShaderNodeLightPath")
strength = N("ShaderNodeMix")
strength.data_type = "FLOAT"
strength.inputs[2].default_value = sky["light_strength"]
strength.inputs[3].default_value = 1.0
L(lp.outputs["Is Camera Ray"], strength.inputs["Factor"])

bg = N("ShaderNodeBackground")
L(skymix.outputs[2], bg.inputs["Color"])
L(strength.outputs[0], bg.inputs["Strength"])
wo = N("ShaderNodeOutputWorld")
L(bg.outputs["Background"], wo.inputs["Surface"])

# ---------------------------------------------------------------------------
# Render settings
# ---------------------------------------------------------------------------
R = S["render"]
scene.render.engine = "CYCLES"
cyc = scene.cycles
cyc.device = "CPU"
if R.get("gpu"):  # opt-in: Metal page-faults on this scene on some Macs
  try:
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "METAL"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = True
    cyc.device = "GPU"
  except Exception as ex:  # noqa: BLE001
    print("  no GPU:", ex)
print("  cycles device:", cyc.device)
cyc.samples = R["samples"]
cyc.use_denoising = True
cyc.max_bounces = 4
scene.render.resolution_x = R["w"]
scene.render.resolution_y = R["h"]
scene.render.resolution_percentage = 100
scene.view_settings.view_transform = "Standard"
scene.view_settings.look = "None"
scene.view_settings.exposure = 0.0
scene.render.image_settings.file_format = "PNG"
scene.render.filepath = R["out"]


# ---------------------------------------------------------------------------
# Compositor: anisotropic Kuwahara for a painted look
# ---------------------------------------------------------------------------
def set_input(node, name, value):
    if name in node.inputs:
        node.inputs[name].default_value = value
        return True
    if hasattr(node, name.lower().replace(" ", "_")):
        setattr(node, name.lower().replace(" ", "_"), value)
        return True
    return False


def compositor():
    tree = bpy.data.node_groups.new("paint_comp", "CompositorNodeTree")
    scene.compositing_node_group = tree
    tree.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    rl = tree.nodes.new("CompositorNodeRLayers")
    kw = tree.nodes.new("CompositorNodeKuwahara")
    out = tree.nodes.new("NodeGroupOutput")
    print("  kuwahara inputs:", [i.name for i in kw.inputs])
    for k, v in (("Size", 7), ("Uniformity", 4), ("Sharpness", 0.6), ("Eccentricity", 1.0)):
        set_input(kw, k, v)
    if "Type" in kw.inputs:
        try:
            kw.inputs["Type"].default_value = "Anisotropic"
        except Exception as ex:  # noqa: BLE001
            print("  kuwahara type:", ex)
    tree.links.new(rl.outputs["Image"], kw.inputs["Image"])
    tree.links.new(kw.outputs["Image"], out.inputs[0])


if R.get("painterly", True):
    try:
        compositor()
    except Exception as ex:  # noqa: BLE001
        print("  compositor skipped:", ex)

try:
    bpy.ops.render.render(write_still=True)
except RuntimeError as ex:  # Metal occasionally faults; CPU always works
    print("  GPU render failed, retrying on CPU:", str(ex)[:120])
    cyc.device = "CPU"
    bpy.ops.render.render(write_still=True)
print("  saved", R["out"])
