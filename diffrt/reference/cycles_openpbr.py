"""Runs inside Blender: build the diffrt npz scene, map OpenPBR to Principled BSDF, render EXR.

blender -b --factory-startup --python-exit-code 1 --python cycles_openpbr.py -- request.json

Coordinates: the npz is Y-up (USD); Blender is Z-up, so points/normals/camera are rotated by
+90 deg about X (x, y, z) -> (x, -z, y). Textures are linear float (sRGB already decoded).
"""
import json
import sys
from pathlib import Path

import numpy as np

import bpy
from mathutils import Matrix

RX = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)   # y-up -> z-up for row vectors p @ RX.T


def to_blender(p):
    return np.asarray(p, float) @ RX.T


def image_from_array(name, arr):
    """(H,W,3) linear float, row 0 = top -> Blender float image (bottom row first), Non-Color."""
    h, w, _ = arr.shape
    img = bpy.data.images.new(name, w, h, alpha=True, float_buffer=True)
    try:
        img.colorspace_settings.name = 'Non-Color'   # must come first: changing it resets the pixel buffer
    except Exception:
        pass
    rgba = np.concatenate([arr[::-1], np.ones((h, w, 1), np.float32)], -1)
    img.pixels.foreach_set(rgba.astype(np.float32).ravel())
    img.update()
    return img


def make_material(index, spec, textures, sss_method):
    params = spec['params']
    tex = spec.get('textures', {})
    mat = bpy.data.materials.new(f"mat{index}_{spec['name']}")
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    nodes.clear()
    out = nodes.new('ShaderNodeOutputMaterial')
    bsdf = nodes.new('ShaderNodeBsdfPrincipled')
    links.new(bsdf.outputs['BSDF'], out.inputs['Surface'])
    bsdf.subsurface_method = sss_method

    def color(name, default):
        v = params.get(name, default)
        return tuple(v) if hasattr(v, '__len__') else (float(v),) * 3

    def scalar(name, default):
        v = params.get(name, default)
        return float(v[0]) if hasattr(v, '__len__') else float(v)

    def connect_color(input_name, param, default, scale=1.0):
        key = tex.get(param)
        if key is not None and key in textures:
            node = nodes.new('ShaderNodeTexImage')
            node.image = image_from_array(f'{index}_{param}', textures[key])
            node.interpolation = 'Linear'
            node.extension = 'REPEAT'
            uvn = nodes.new('ShaderNodeUVMap')
            uvn.uv_map = 'st'
            links.new(uvn.outputs['UV'], node.inputs['Vector'])
            src = node.outputs['Color']
            if abs(scale - 1.0) > 1e-6:
                mix = nodes.new('ShaderNodeMix')
                mix.data_type = 'RGBA'
                mix.blend_type = 'MULTIPLY'
                mix.inputs['Factor'].default_value = 1.0
                links.new(src, mix.inputs[6])
                mix.inputs[7].default_value = (scale, scale, scale, 1.0)
                src = mix.outputs[2]
            links.new(src, bsdf.inputs[input_name])
        else:
            c = color(param, default)
            bsdf.inputs[input_name].default_value = (c[0] * scale, c[1] * scale, c[2] * scale, 1.0)

    base_w = scalar('base_weight', 1.0)
    connect_color('Base Color', 'base_color', (0.8, 0.8, 0.8), base_w)
    bsdf.inputs['Metallic'].default_value = scalar('base_metalness', 0.0)
    bsdf.inputs['Roughness'].default_value = scalar('specular_roughness', 0.3)
    bsdf.inputs['IOR'].default_value = scalar('specular_ior', 1.5)
    bsdf.inputs['Specular IOR Level'].default_value = 0.5 * scalar('specular_weight', 1.0)
    bsdf.inputs['Coat Weight'].default_value = scalar('coat_weight', 0.0)
    bsdf.inputs['Coat Roughness'].default_value = scalar('coat_roughness', 0.0)
    bsdf.inputs['Coat IOR'].default_value = scalar('coat_ior', 1.6)
    bsdf.inputs['Coat Tint'].default_value = (*color('coat_color', (1, 1, 1)), 1.0)
    bsdf.inputs['Subsurface Weight'].default_value = scalar('subsurface_weight', 0.0)
    bsdf.inputs['Subsurface Radius'].default_value = color('subsurface_radius_scale', (1.0, 0.5, 0.25))
    bsdf.inputs['Subsurface Scale'].default_value = scalar('subsurface_radius', 1.0) * scalar('subsurface_scale', 1.0)
    if 'Subsurface IOR' in bsdf.inputs:
        bsdf.inputs['Subsurface IOR'].default_value = 1.4
    bsdf.inputs['Emission Color'].default_value = (*color('emission_color', (1, 1, 1)), 1.0)
    bsdf.inputs['Emission Strength'].default_value = scalar('emission_luminance', 0.0)
    return mat


def build_scene(req):
    data = np.load(req['npz'])
    verts = to_blender(data['verts']).astype(np.float32)
    faces = data['faces'].astype(np.int64)
    normals = data['normals'].reshape(-1, 3) @ RX.T
    uvs = data['uvs'].reshape(-1, 2)
    mat_id = data['mat_id']
    materials = json.loads(str(data['materials']))
    textures = {k[4:]: data[k] for k in data.files if k.startswith('tex/')}

    scene = bpy.context.scene
    for obj in list(scene.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    mesh = bpy.data.meshes.new('diffrt')
    mesh.from_pydata(verts.tolist(), [], faces.tolist())
    for i, spec in enumerate(materials):
        mesh.materials.append(make_material(i, spec, textures, req.get('sss_method', 'RANDOM_WALK')))
    mesh.polygons.foreach_set('material_index', mat_id.astype(np.int32))
    uv_layer = mesh.uv_layers.new(name='st')
    uv_layer.data.foreach_set('uv', uvs.astype(np.float32).ravel())
    mesh.polygons.foreach_set('use_smooth', np.ones(len(faces), bool))
    nrm = normals / np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-20)
    mesh.normals_split_custom_set([tuple(n) for n in nrm])
    mesh.update()
    mesh.validate()
    obj = bpy.data.objects.new('diffrt', mesh)
    scene.collection.objects.link(obj)

    # camera (same mapping as server/vhuman/reconstruction/cycles_scene.py, rotated to z-up)
    cam = req['camera']
    h, w = req['hw']
    cd = bpy.data.cameras.new('cam')
    cd.sensor_fit = cam['sensor_fit']
    cd.sensor_height = cam['sensor_height']
    cd.lens = cam['lens']
    cd.shift_x, cd.shift_y = cam['shift_x'], cam['shift_y']
    cd.clip_start, cd.clip_end = 1e-3, 1e4
    co = bpy.data.objects.new('cam', cd)
    M = np.asarray(cam['matrix_world'], float)
    R4 = np.eye(4)
    R4[:3, :3] = RX
    co.matrix_world = Matrix((R4 @ M).tolist())
    scene.collection.objects.link(co)
    scene.camera = co

    # world
    env = req['env']
    world = bpy.data.worlds.new('world')
    world.use_nodes = True
    wn, wl = world.node_tree.nodes, world.node_tree.links
    wn.clear()
    wout = wn.new('ShaderNodeOutputWorld')
    bg = wn.new('ShaderNodeBackground')
    bg.inputs['Color'].default_value = (*env['color'], 1.0)
    bg.inputs['Strength'].default_value = env['strength']
    wl.new(bg.outputs['Background'], wout.inputs['Surface'])
    if env.get('image'):
        et = wn.new('ShaderNodeTexEnvironment')
        et.image = bpy.data.images.load(env['image'])
        et.interpolation = 'Linear'
        mul = wn.new('ShaderNodeMix')
        mul.data_type = 'RGBA'
        mul.blend_type = 'MULTIPLY'
        mul.inputs['Factor'].default_value = 1.0
        wl.new(et.outputs['Color'], mul.inputs[6])
        mul.inputs[7].default_value = (*env['color'], 1.0)
        wl.new(mul.outputs[2], bg.inputs['Color'])
    scene.world = world

    # render settings
    scene.render.engine = 'CYCLES'
    cyc = scene.cycles
    prefs = bpy.context.preferences.addons['cycles'].preferences
    if req.get('device', 'cpu') == 'hip':
        prefs.compute_device_type = 'HIP'
        prefs.get_devices()
        found = False
        for d in prefs.devices:
            d.use = d.type == 'HIP'
            found |= d.use
        cyc.device = 'GPU' if found else 'CPU'
        if not found:
            print('WARNING: no HIP device, rendering on CPU')
    else:
        cyc.device = 'CPU'
    cyc.samples = req['samples']
    cyc.use_adaptive_sampling = False
    cyc.use_denoising = False
    cyc.max_bounces = req['max_bounces']
    cyc.diffuse_bounces = req['max_bounces']
    cyc.glossy_bounces = req['max_bounces']
    cyc.transmission_bounces = req['max_bounces']
    cyc.volume_bounces = 0
    cyc.transparent_max_bounces = 8
    cyc.sample_clamp_direct = 0
    cyc.sample_clamp_indirect = 0
    cyc.blur_glossy = 0.0
    cyc.caustics_reflective = True
    cyc.caustics_refractive = True
    cyc.pixel_filter_type = 'BOX'
    cyc.filter_width = req.get('filter_width', 1.0)
    cyc.seed = req.get('seed', 0)
    scene.render.resolution_x, scene.render.resolution_y = w, h
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = bool(req.get('film_transparent', True))
    scene.render.use_persistent_data = False
    scene.render.image_settings.file_format = 'OPEN_EXR'
    scene.render.image_settings.color_mode = 'RGBA'
    scene.render.image_settings.color_depth = '16'
    scene.render.image_settings.exr_codec = 'ZIP'
    try:
        scene.view_settings.view_transform = 'Standard'
    except Exception:
        pass
    try:
        scene.render.image_settings.color_management = 'OVERRIDE'
        scene.render.image_settings.view_settings.view_transform = 'Standard'
    except Exception:
        pass
    scene.render.filepath = req['out'] + '.exr'
    scene.render.use_file_extension = False


def main():
    req = json.loads(Path(sys.argv[sys.argv.index('--') + 1]).read_text())
    build_scene(req)
    if req.get('save_blend'):
        bpy.ops.wm.save_as_mainfile(filepath=req['out'] + '.blend')
    bpy.ops.render.render(write_still=True)
    print('diffrt cycles wrote', req['out'] + '.exr')


if __name__ == '__main__':
    main()
