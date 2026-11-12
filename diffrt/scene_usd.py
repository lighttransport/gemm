"""Load a USD scene with MaterialX OpenPBR materials through LightUSD into torch tensors.

LightUSD (the renamed TinyUSDZ) is imported from `DIFFRT_LIGHTUSD_PY` or the default
checkout. Meshes are flattened to world space; normals and UVs are kept per corner
(ntris, 3, k) because tydra emits face-varying attributes. OpenPBR parameters are read
from the raw shader prim attributes (`inputs:*`) because tydra's render-material view
folds `subsurface_radius_scale` into `subsurface_radius` and drops the scalar radius.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

DEFAULT_LIGHTUSD_PY = '/home/syoyo/work/tinyusdz/large-scene/python'
SPHERE_SCENE = Path('/home/syoyo/work/tinyusdz/large-scene/models/openpbr-subsurface-sphere.usda')

# OpenPBR surface inputs we route (name -> (default, channels)).
OPENPBR_DEFAULTS = {
    'base_weight': (1.0, 1), 'base_color': ((0.8, 0.8, 0.8), 3), 'base_metalness': (0.0, 1),
    'base_diffuse_roughness': (0.0, 1),
    'specular_weight': (1.0, 1), 'specular_color': ((1.0, 1.0, 1.0), 3), 'specular_roughness': (0.3, 1),
    'specular_ior': (1.5, 1), 'specular_anisotropy': (0.0, 1),
    'transmission_weight': (0.0, 1),
    'subsurface_weight': (0.0, 1), 'subsurface_color': ((0.8, 0.8, 0.8), 3), 'subsurface_radius': (1.0, 1),
    'subsurface_radius_scale': ((1.0, 0.5, 0.25), 3), 'subsurface_scale': (1.0, 1), 'subsurface_anisotropy': (0.0, 1),
    'coat_weight': (0.0, 1), 'coat_color': ((1.0, 1.0, 1.0), 3), 'coat_roughness': (0.0, 1), 'coat_ior': (1.6, 1),
    'fuzz_weight': (0.0, 1),
    'emission_luminance': (0.0, 1), 'emission_color': ((1.0, 1.0, 1.0), 3),
    'geometry_opacity': (1.0, 1),
}


def import_lightusd():
    path = os.environ.get('DIFFRT_LIGHTUSD_PY', DEFAULT_LIGHTUSD_PY)
    if path and path not in sys.path:
        sys.path.insert(0, path)
    import lightusd  # noqa: F401
    from lightusd import tydra
    return lightusd, tydra


@dataclass
class Material:
    """One OpenPBR material. Scalars/colors are python values; textured inputs hold a texture key."""
    name: str
    shader: str
    params: dict = field(default_factory=dict)      # name -> float | tuple
    textures: dict = field(default_factory=dict)    # name -> texture key in SceneTensors.textures
    srgb_textures: set = field(default_factory=set)


@dataclass
class SceneTensors:
    verts: torch.Tensor          # (N,3) world space
    faces: torch.Tensor          # (M,3) int64
    normals: torch.Tensor        # (M,3,3) per-corner shading normals (world)
    uvs: torch.Tensor            # (M,3,2)
    mat_id: torch.Tensor         # (M,) int64 index into materials
    materials: list[Material]
    textures: dict               # key -> (H,W,C) float32 tensor, linear
    meters_per_unit: float
    up_axis: str
    path: Path
    mesh_ranges: list = field(default_factory=list)  # (prim_path, first_tri, ntris)

    @property
    def ntris(self):
        return self.faces.shape[0]

    def tri_verts(self):
        return self.verts[self.faces]  # (M,3,3)

    def to(self, device):
        for k in ('verts', 'faces', 'normals', 'uvs', 'mat_id'):
            setattr(self, k, getattr(self, k).to(device))
        self.textures = {k: v.to(device) for k, v in self.textures.items()}
        return self


def _as_np(x, dtype=np.float32):
    return np.ascontiguousarray(np.asarray(x), dtype=dtype)


def _geometric_normals(tv):
    n = np.cross(tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0])
    return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-20)


def _node_transforms(scene):
    """prim_path -> 4x4 world transform (row-major numpy)."""
    out = {}
    for node in scene.nodes:
        try:
            m = _as_np(node.world_transform, np.float64).reshape(4, 4)
        except Exception:
            m = np.eye(4)
        out[str(node.prim_path)] = m
    return out


def _apply_xform(points, m):
    """USD matrices are row-vector convention (p' = p @ M)."""
    p = np.concatenate([points, np.ones((len(points), 1), points.dtype)], 1) @ m.astype(points.dtype)
    return p[:, :3]


def _xform_normals(normals, m):
    # row-vector convention p' = p @ M, so normals transform as n' = n @ M^{-1}
    n = normals @ np.linalg.inv(m[:3, :3]).astype(normals.dtype)
    return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-20)


def _read_shader_params(stage, material_prim_path):
    """Raw OpenPBR inputs from the shader connected to the material's surface output."""
    try:
        mat = stage.prim_at(material_prim_path)
    except Exception:
        return 'unknown', {}, {}
    shader = None
    for child in mat.children:
        try:
            if child.type_name == 'Shader' and child.attribute('info:id').get() in ('OpenPBRSurface', 'ND_open_pbr_surface_surfaceshader', 'ND_open_pbr_surface'):
                shader = child
                break
        except Exception:
            continue
    if shader is None:
        for child in mat.children:
            if child.type_name == 'Shader':
                shader = child
                break
    if shader is None:
        return 'unknown', {}, {}
    sid = shader.attribute('info:id').get()
    params, tex = {}, {}
    for name in shader.attributes:
        if not name.startswith('inputs:'):
            continue
        key = name[len('inputs:'):]
        attr = shader.attribute(name)
        value = None
        try:
            value = attr.get()
        except Exception:
            value = None
        connected = None
        try:
            connected = attr.connections if hasattr(attr, 'connections') else None
        except Exception:
            connected = None
        if value is not None and not isinstance(value, str):
            params[key] = tuple(float(v) for v in value) if hasattr(value, '__len__') else float(value)
        if connected:
            tex[key] = connected
    return sid, params, tex


def _load_image(path: Path) -> np.ndarray:
    import imageio.v3 as iio
    img = iio.imread(path)
    if img.ndim == 2:
        img = img[..., None]
    if img.dtype == np.uint8:
        img = img.astype(np.float32) / 255.0
        img = np.where(img <= 0.04045, img / 12.92, ((img + 0.055) / 1.055) ** 2.4)  # sRGB -> linear
    elif img.dtype == np.uint16:
        img = img.astype(np.float32) / 65535.0
        img = np.where(img <= 0.04045, img / 12.92, ((img + 0.055) / 1.055) ** 2.4)
    return np.ascontiguousarray(img[..., :3] if img.shape[-1] >= 3 else np.repeat(img, 3, -1), np.float32)


def load_scene(path, device='cpu', load_textures=True) -> SceneTensors:
    path = Path(path)
    lightusd, tydra = import_lightusd()
    stage = lightusd.load(str(path))
    scene = tydra.to_render_scene(stage, load_textures=False)
    xforms = _node_transforms(scene)

    verts, faces, normals, uvs, mat_ids, ranges = [], [], [], [], [], []
    base = 0
    for mesh in scene.meshes:
        P = _as_np(mesh.points).reshape(-1, 3)
        idx = _as_np(mesh.triangulated_indices, np.int64).reshape(-1, 3)
        m = xforms.get(str(mesh.prim_path), np.eye(4))
        Pw = _apply_xform(P.astype(np.float64), m).astype(np.float32)
        tv = Pw[idx]
        gn = _geometric_normals(tv)
        if mesh.normals is not None and len(np.asarray(mesh.normals)):
            N = _as_np(mesh.normals).reshape(-1, 3)
            N = N.reshape(-1, 3, 3) if len(N) == 3 * len(idx) else N[idx]
            N = _xform_normals(N.reshape(-1, 3), m).reshape(-1, 3, 3)
        else:
            N = np.repeat(gn[:, None], 3, 1)
        if mesh.texcoords0 is not None and len(np.asarray(mesh.texcoords0)):
            T = _as_np(mesh.texcoords0).reshape(-1, 2)
            T = T.reshape(-1, 3, 2) if len(T) == 3 * len(idx) else T[idx]
        else:
            T = np.zeros((len(idx), 3, 2), np.float32)
        verts.append(Pw)
        faces.append(idx + base)
        normals.append(N.astype(np.float32))
        uvs.append(T.astype(np.float32))
        mid = int(mesh.material_id) if mesh.material_id is not None and int(mesh.material_id) >= 0 else 0
        mat_ids.append(np.full(len(idx), mid, np.int64))
        ranges.append((str(mesh.prim_path), base and sum(len(f) for f in faces[:-1]), len(idx)))
        base += len(P)

    materials, textures = [], {}
    for i, rm in enumerate(scene.materials):
        sid, params, _ = _read_shader_params(stage, str(rm.prim_path))
        mat = Material(name=str(rm.name), shader=str(rm.shader or sid), params=dict(params))
        for key in OPENPBR_DEFAULTS:
            try:
                v = rm.param(key)
            except Exception:
                v = None
            if v is None:
                continue
            if hasattr(v, 'asset_path'):  # RenderTexture
                tex_key = f'{i}:{key}'
                mat.textures[key] = tex_key
                if key in ('base_color', 'subsurface_color', 'specular_color', 'coat_color', 'emission_color'):
                    mat.srgb_textures.add(key)
                if load_textures:
                    tex_path = None
                    try:
                        tex_path = Path(v.image.resolved_path) if v.image is not None and v.image.resolved_path else None
                    except Exception:
                        tex_path = None
                    if tex_path is None:
                        tex_path = (path.parent / str(v.asset_path)).resolve()
                    if tex_path.is_file():
                        textures[tex_key] = torch.from_numpy(_load_image(tex_path))
            elif key not in mat.params and not params:
                # no raw shader inputs found: fall back to tydra's view (which folds subsurface radius/scale)
                mat.params[key] = tuple(float(x) for x in v[:OPENPBR_DEFAULTS[key][1]]) if OPENPBR_DEFAULTS[key][1] == 3 else float(v[0])
        for key, (default, ch) in OPENPBR_DEFAULTS.items():
            if key not in mat.params and key not in mat.textures:
                mat.params[key] = default
            elif key in mat.params and ch == 3 and not hasattr(mat.params[key], '__len__'):
                mat.params[key] = (mat.params[key],) * 3
            elif key in mat.params and ch == 1 and hasattr(mat.params[key], '__len__'):
                mat.params[key] = float(mat.params[key][0])
        materials.append(mat)
    if not materials:
        materials.append(Material('default', 'openpbr', {k: d for k, (d, _) in OPENPBR_DEFAULTS.items()}))

    st = SceneTensors(
        verts=torch.from_numpy(np.concatenate(verts)), faces=torch.from_numpy(np.concatenate(faces)),
        normals=torch.from_numpy(np.concatenate(normals)), uvs=torch.from_numpy(np.concatenate(uvs)),
        mat_id=torch.from_numpy(np.concatenate(mat_ids)), materials=materials, textures=textures,
        meters_per_unit=float(scene.meters_per_unit or 1.0), up_axis=str(scene.up_axis or 'Y'), path=path,
        mesh_ranges=ranges)
    return st.to(device)


def save_npz(scene: SceneTensors, out: Path):
    """Cache for processes without LightUSD (e.g. inside Blender)."""
    import json
    np.savez_compressed(out, verts=scene.verts.cpu().numpy(), faces=scene.faces.cpu().numpy(),
                        normals=scene.normals.cpu().numpy(), uvs=scene.uvs.cpu().numpy(),
                        mat_id=scene.mat_id.cpu().numpy(),
                        materials=json.dumps([dict(name=m.name, shader=m.shader, params=m.params, textures=m.textures,
                                                   srgb=sorted(m.srgb_textures)) for m in scene.materials]),
                        meta=json.dumps(dict(meters_per_unit=scene.meters_per_unit, up_axis=scene.up_axis,
                                             path=str(scene.path), mesh_ranges=scene.mesh_ranges)),
                        **{f'tex/{k}': v.cpu().numpy() for k, v in scene.textures.items()})
