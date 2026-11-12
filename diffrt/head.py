"""Load a vhuman head candidate (compare_v1/<id>/head/reconstruction/mh) as a diffrt scene.

geometry.npz: `neutral` (N,3) metres, `triangles` (M,3), `triangle_uvs` (M,3,2) with v=0 at the
image top (cycles_scene.py flips v when building the UV layer; diffrt's texture lookup expects
v=0 at the bottom so the same flip is applied here). skin_basecolor.png is sRGB albedo,
skin_orm.png is linear (AO, roughness, metallic). The default skin material mirrors
cycles_scene.full_skin_graph: roughness .55, specular level .42 (OpenPBR specular_weight .84),
RANDOM_WALK_SKIN weight .6 scale .5 radius (3.67, 1.37, .68) mm → Burley mean free paths
(1.835, .685, .34) mm.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from .camera import Camera, View, look_at
from .scene_usd import SceneTensors, Material, OPENPBR_DEFAULTS

SKIN_DEFAULT = dict(base_weight=1.0, base_color=(0.6, 0.45, 0.4), specular_weight=0.84, specular_roughness=0.55,
                    specular_ior=1.45, subsurface_weight=0.6, subsurface_color=(0.6, 0.45, 0.4),
                    subsurface_radius=0.001835, subsurface_radius_scale=(1.0, 0.3733, 0.1853), subsurface_scale=1.0,
                    coat_weight=0.0)


def load_texture(path: Path, size: int | None, srgb: bool) -> torch.Tensor:
    import imageio.v3 as iio
    img = np.asarray(iio.imread(path))
    if img.ndim == 2:
        img = img[..., None]
    img = img[..., :3].astype(np.float32) / (255.0 if img.dtype == np.uint8 else 65535.0)
    if img.shape[-1] == 1:
        img = np.repeat(img, 3, -1)
    if srgb:
        img = np.where(img <= 0.04045, img / 12.92, ((img + 0.055) / 1.055) ** 2.4)
    t = torch.from_numpy(np.ascontiguousarray(img, np.float32))
    if size and size != t.shape[0]:
        t = torch.nn.functional.interpolate(t.permute(2, 0, 1)[None], size=(size, size), mode='area')[0].permute(1, 2, 0).contiguous()
    return t


def vertex_normals(V: torch.Tensor, F: torch.Tensor) -> torch.Tensor:
    tv = V[F]
    fn = torch.cross(tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0], dim=-1)   # area weighted
    N = torch.zeros_like(V)
    for k in range(3):
        N.index_add_(0, F[:, k], fn)
    return N / N.norm(dim=-1, keepdim=True).clamp_min(1e-20)


def load_head(candidate: Path, device='cuda', texture_size=1024, material: dict | None = None,
              roughness_from_orm=False, full=False) -> SceneTensors:
    candidate = Path(candidate)
    g = np.load(candidate / 'geometry.npz', allow_pickle=False)
    key = 'full_' if full else ''
    V = torch.as_tensor(np.asarray(g[key + 'neutral'], np.float32), device=device)
    F = torch.as_tensor(np.asarray(g[key + 'triangles'], np.int64), device=device)
    uv = torch.as_tensor(np.asarray(g[key + 'triangle_uvs'], np.float32), device=device).clone()
    uv[..., 1] = 1 - uv[..., 1]
    N = vertex_normals(V, F)[F]                      # (M,3,3) smooth per-corner normals
    params = {k: d for k, (d, _) in OPENPBR_DEFAULTS.items()}
    params.update(SKIN_DEFAULT)
    params.update(material or {})
    mat = Material(name='skin', shader='openpbr', params=params)
    textures = {}
    if (candidate / 'skin_basecolor.png').is_file():
        textures['0:base_color'] = load_texture(candidate / 'skin_basecolor.png', texture_size, srgb=True)
        mat.textures['base_color'] = '0:base_color'
        mat.textures['subsurface_color'] = '0:base_color'   # one albedo map drives both (Cycles scatters with base colour)
        mat.srgb_textures.update({'base_color', 'subsurface_color'})
    if roughness_from_orm and (candidate / 'skin_orm.png').is_file():
        orm = load_texture(candidate / 'skin_orm.png', texture_size, srgb=False)
        textures['0:specular_roughness'] = orm[..., 1:2].repeat(1, 1, 3).contiguous()
        mat.textures['specular_roughness'] = '0:specular_roughness'
    sc = SceneTensors(verts=V, faces=F, normals=N.contiguous(), uvs=uv, mat_id=torch.zeros(len(F), dtype=torch.long, device=device),
                      materials=[mat], textures={k: v.to(device) for k, v in textures.items()}, meters_per_unit=1.0,
                      up_axis='Y', path=candidate, mesh_ranges=[('skin', 0, len(F))])
    return sc


def head_views(sc: SceneTensors, hw=(256, 256), yaws=(0.0, 40.0, -40.0), pitch=0.0, distance=None, fov=18.0, pitches=None,
               zooms=None) -> list[View]:
    """Portrait cameras orbiting the head centre at the given yaw angles (degrees; +yaw = camera to the head's left).
    `pitches` (same length as yaws) overrides the common pitch per view; `zooms` (same length) narrows the field of
    view by that factor from the same orbit (close-ups of the face centre)."""
    V = sc.verts.detach().cpu().numpy()
    lo, hi = V.min(0), V.max(0)
    centre = (lo + hi) / 2
    size = float(np.linalg.norm(hi - lo))
    distance = distance or 1.6 * size / math.tan(math.radians(fov) / 2) / 2
    views = []
    for i, yaw in enumerate(yaws):
        a, p = math.radians(yaw), math.radians(pitch if pitches is None else pitches[i])
        origin = centre + distance * np.array([math.sin(a) * math.cos(p), math.sin(p), math.cos(a) * math.cos(p)])
        z = 1.0 if zooms is None else float(zooms[i])
        focal = 0.5 * hw[0] / math.tan(math.radians(fov) / 2) * z
        cam = Camera(focal, hw[1] / 2, hw[0] / 2, origin, look_at(origin, centre))
        views.append(View(cam, hw))
    return views
