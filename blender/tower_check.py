"""Render the exported tower.glb alone, to check the bake survived the trip.

blender -b --factory-startup -P blender/tower_check.py -- game/assets/tower/tower.glb out/tower/asset_check.png
"""
import math
import sys

import bpy
from mathutils import Vector

glb, out = sys.argv[sys.argv.index("--") + 1:][:2]
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
bpy.ops.import_scene.gltf(filepath=glb)
objs = [o for o in scene.objects if o.type == "MESH"]
print("  imported", [(o.name, len(o.data.polygons)) for o in objs])

# a plain ground disc and a low sun
bpy.ops.mesh.primitive_circle_add(vertices=64, radius=12, fill_type="NGON")
g = bpy.context.active_object
gm = bpy.data.materials.new("g")
gm.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.1, 0.2, 0.04, 1)
g.data.materials.append(gm)
sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
sun.data.energy = 5
sun.data.color = (1.0, 0.82, 0.6)
sun.rotation_euler = (math.radians(68), 0, math.radians(-40))
scene.collection.objects.link(sun)
world = bpy.data.worlds.new("w")
scene.world = world
world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.45, 0.6, 0.85, 1)
world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.6

cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
cam.data.lens = 35
cam.location = (-2.5, -10.5, 2.0)
cam.rotation_euler = (Vector((0.2, 0, 2.3)) - cam.location).to_track_quat("-Z", "Y").to_euler()
scene.collection.objects.link(cam)
scene.camera = cam
scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
scene.cycles.samples = 48
scene.render.resolution_x, scene.render.resolution_y = 1000, 700
scene.view_settings.view_transform = "AgX"
scene.render.filepath = out
bpy.ops.render.render(write_still=True)
