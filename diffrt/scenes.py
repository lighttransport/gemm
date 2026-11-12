"""Test-scene helpers: compose SceneTensors (sphere + emissive quad, furnace, ...)."""
from __future__ import annotations

import numpy as np
import torch

from .scene_usd import SceneTensors, Material, OPENPBR_DEFAULTS, load_scene, SPHERE_SCENE


def default_material(name, **overrides) -> Material:
    params = {k: d for k, (d, _) in OPENPBR_DEFAULTS.items()}
    params.update(overrides)
    return Material(name=name, shader='openpbr', params=params)


def emitter_material(name, radiance=(1., 1., 1.), strength=1.0) -> Material:
    """Pure emitter: black base, no specular (Cycles: Base Color 0, Specular IOR Level 0)."""
    return default_material(name, base_weight=0.0, base_color=(0., 0., 0.), specular_weight=0.0,
                            emission_color=tuple(radiance), emission_luminance=float(strength))


def append_mesh(scene: SceneTensors, verts: np.ndarray, faces: np.ndarray, material: Material, name='mesh',
                normals: np.ndarray | None = None, uvs: np.ndarray | None = None) -> SceneTensors:
    """Append a mesh with its own material (flat shading when normals is None)."""
    dev = scene.verts.device
    V = torch.as_tensor(np.asarray(verts, np.float32), device=dev)
    F = torch.as_tensor(np.asarray(faces, np.int64), device=dev)
    tv = V[F]
    if normals is None:
        n = torch.cross(tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0], dim=-1)
        n = n / n.norm(dim=-1, keepdim=True).clamp_min(1e-20)
        N = n[:, None].expand(-1, 3, -1).contiguous()
    else:
        N = torch.as_tensor(np.asarray(normals, np.float32), device=dev).reshape(-1, 3, 3)
    T = torch.zeros((len(F), 3, 2), device=dev) if uvs is None else torch.as_tensor(np.asarray(uvs, np.float32), device=dev).reshape(-1, 3, 2)
    base = scene.verts.shape[0]
    mid = len(scene.materials)
    scene.mesh_ranges.append((name, scene.faces.shape[0], len(F)))
    scene.verts = torch.cat([scene.verts, V])
    scene.faces = torch.cat([scene.faces, F + base])
    scene.normals = torch.cat([scene.normals, N])
    scene.uvs = torch.cat([scene.uvs, T])
    scene.mat_id = torch.cat([scene.mat_id, torch.full((len(F),), mid, dtype=torch.long, device=dev)])
    scene.materials = list(scene.materials) + [material]
    return scene


def quad(center, normal, size, up=(0., 1., 0.)):
    """Two-triangle quad of side `size` centred at `center` facing `normal`."""
    c, n = np.asarray(center, float), np.asarray(normal, float)
    n /= np.linalg.norm(n)
    u = np.cross(n, np.asarray(up, float))
    if np.linalg.norm(u) < 1e-6:
        u = np.cross(n, (1., 0., 0.))
    u /= np.linalg.norm(u)
    v = np.cross(u, n)
    h = size / 2
    V = np.stack([c - h * u - h * v, c + h * u - h * v, c + h * u + h * v, c - h * u + h * v]).astype(np.float32)
    F = np.array([[0, 1, 2], [0, 2, 3]], np.int64)
    return V, F


def sphere_quad_light(device='cuda', light_pos=(1.5, 2.0, 2.0), light_size=1.0, light_radiance=8.0,
                      sphere_material: dict | None = None) -> SceneTensors:
    """OpenPBR sphere (LightUSD scene) plus a square emitter aimed at the origin."""
    sc = load_scene(SPHERE_SCENE, device=device)
    if sphere_material:
        sc.materials[0].params.update(sphere_material)
        for k in sphere_material:
            sc.materials[0].textures.pop(k, None)
    n = -np.asarray(light_pos, float)
    V, F = quad(light_pos, n, light_size)
    return append_mesh(sc, V, F, emitter_material('quad_light', (1., 1., 1.), light_radiance), 'quad_light')


def plane_quad_light(device='cuda', size=6.0, light_pos=(1.0, 0.6, 0.0), light_size=0.5, light_radiance=20.0,
                     material: dict | None = None) -> SceneTensors:
    """Flat SSS test plane (y=0, facing +y) with a small emitter above one side: radiance away from the
    light grows with the subsurface radius, which makes d(image)/d(radius) testable without curvature."""
    sc = load_scene(SPHERE_SCENE, device=device)
    V, F = quad((0, 0, 0), (0, 1, 0), size)
    dev = sc.verts.device
    sc.verts = torch.as_tensor(V, device=dev)
    sc.faces = torch.as_tensor(F, device=dev)
    sc.normals = torch.tensor([0., 1., 0.], device=dev).expand(2, 3, 3).contiguous()
    sc.uvs = torch.zeros((2, 3, 2), device=dev)
    sc.mat_id = torch.zeros(2, dtype=torch.long, device=dev)
    sc.mesh_ranges = [('plane', 0, 2)]
    sc.materials = [sc.materials[0]]
    sc.materials[0].textures.clear()
    if material:
        sc.materials[0].params.update(material)
    V, F = quad(light_pos, (0, -1, 0), light_size, up=(0, 0, 1))
    return append_mesh(sc, V, F, emitter_material('quad_light', (1., 1., 1.), light_radiance), 'quad_light')


def box_mesh(lo, hi):
    """Closed axis-aligned box: 8 verts, 12 outward-wound triangles."""
    (x0, y0, z0), (x1, y1, z1) = lo, hi
    V = np.array([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
                  [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]], np.float32)
    F = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
                  [2, 3, 7], [2, 7, 6], [1, 2, 6], [1, 6, 5], [3, 0, 4], [3, 4, 7]], np.int64)
    return V, F


def slab_scene(device='cuda', material: dict | None = None, half=20.0, depth=10.0) -> SceneTensors:
    """Thick box (top face at y=0) approximating a half-space, flat-shaded with outward normals."""
    sc = load_scene(SPHERE_SCENE, device=device)
    V, F = box_mesh((-half, -depth, -half), (half, 0.0, half))
    dev = sc.verts.device
    sc.verts = torch.as_tensor(V, device=dev)
    sc.faces = torch.as_tensor(F, device=dev)
    tv = sc.verts[sc.faces]
    n = torch.cross(tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0], dim=-1)
    n = n / n.norm(dim=-1, keepdim=True)
    sc.normals = n[:, None].expand(-1, 3, -1).contiguous()
    sc.uvs = torch.zeros((len(F), 3, 2), device=dev)
    sc.mat_id = torch.zeros(len(F), dtype=torch.long, device=dev)
    sc.mesh_ranges = [('slab', 0, len(F))]
    sc.materials = [sc.materials[0]]
    sc.materials[0].textures.clear()
    if material:
        sc.materials[0].params.update(material)
    return sc
