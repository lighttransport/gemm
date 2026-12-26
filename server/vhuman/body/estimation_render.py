"""Blender side of estimation_eval.py: blender -b --python estimation_render.py -- DIR

Renders DIR/mesh/*.npz (y-up, camera looking along -z) to DIR/render/*.png with a transparent background.
"""
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

out = Path(sys.argv[sys.argv.index("--") + 1])
(out / "render").mkdir(exist_ok=True)

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
scene.cycles.samples = 24
scene.render.threads_mode, scene.render.threads = "FIXED", 12
scene.cycles.use_denoising = True
scene.render.film_transparent = True
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGBA"
scene.view_settings.view_transform = "Standard"
scene.world = bpy.data.worlds.new("w")
scene.world.use_nodes = True
background = scene.world.node_tree.nodes["Background"]
background.inputs["Color"].default_value = (.8, .8, .82, 1)
background.inputs["Strength"].default_value = .55

material = bpy.data.materials.new("body")
material.use_nodes = True
nodes, links = material.node_tree.nodes, material.node_tree.links
shader = nodes["Principled BSDF"]
shader.inputs["Roughness"].default_value = .6
attribute = nodes.new("ShaderNodeAttribute")
attribute.attribute_name = "colour"
links.new(attribute.outputs["Color"], shader.inputs["Base Color"])

camera = bpy.data.cameras.new("c")
eye = bpy.data.objects.new("c", camera)      # default orientation: looks along -z, up +y
scene.collection.objects.link(eye)
scene.camera = eye
lamp = bpy.data.lights.new("s", "SUN")
lamp.angle = math.radians(8)
sun = bpy.data.objects.new("s", lamp)
scene.collection.objects.link(sun)

body = None
for path in sorted((out / "mesh").glob("*.npz")):
    data = np.load(path)
    if body is not None:
        mesh = body.data
        bpy.data.objects.remove(body)
        bpy.data.meshes.remove(mesh)
    mesh = bpy.data.meshes.new("m")
    mesh.from_pydata(data["vertices"].tolist(), [], data["faces"].tolist())
    colour = mesh.attributes.new("colour", "FLOAT_COLOR", "POINT")
    colour.data.foreach_set("color", np.c_[data["colours"], np.ones(len(data["colours"]))].astype(np.float32).ravel())
    for polygon in mesh.polygons:
        polygon.use_smooth = True
    mesh.materials.append(material)
    body = bpy.data.objects.new("m", mesh)
    scene.collection.objects.link(body)
    width, height = (int(v) for v in data["size"])
    scene.render.resolution_x, scene.render.resolution_y = width, height
    camera.sensor_fit, camera.sensor_width = "AUTO", 36.
    camera.lens = float(data["focal"]) * 36. / max(width, height)
    camera.shift_y = float(data["shift"])
    eye.location = data["camera"].tolist()
    across, up = (float(v) for v in data["sun"])
    sun.rotation_euler = Vector((-across, -up, -1.)).to_track_quat("-Z", "Y").to_euler()
    lamp.energy = float(data["strength"])
    scene.render.filepath = str(out / "render" / (path.stem + ".png"))
    bpy.ops.render.render(write_still=True)
