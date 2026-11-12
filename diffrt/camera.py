"""Cameras for diffrt: the vhuman `reference.Camera` convention (camera looks down -z,
image y down, pixel (cx, cy) principal point, focal in pixels) → ray tensors.

Also provides the Cycles mapping used by server/vhuman/reconstruction/cycles_scene.py
(sensor_fit VERTICAL, lens = 36*focal/H, shift from the principal point) so the
reference renderer and diffrt see the same view.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from server.vhuman.reconstruction.reference import Camera  # noqa: F401  (re-export)


def look_at(origin, target, up=(0., 1., 0.)) -> np.ndarray:
    """Rotation (world->camera rows) for a camera at `origin` looking at `target`, -z forward."""
    origin, target, up = (np.asarray(v, float) for v in (origin, target, up))
    f = target - origin
    f /= np.linalg.norm(f)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    return np.stack([r, u, -f])  # rows: camera x, y, z axes in world coordinates


def make_camera(origin, target, fov_deg, hw, up=(0., 1., 0.)) -> Camera:
    """Pinhole camera with vertical field of view `fov_deg` for an (H, W) image."""
    h, w = hw
    focal = 0.5 * h / math.tan(math.radians(fov_deg) / 2)
    return Camera(focal, w / 2, h / 2, np.asarray(origin, float), look_at(origin, target, up))


def pixel_rays(cam: Camera, hw, jitter: torch.Tensor | None = None, device='cuda') -> tuple[torch.Tensor, torch.Tensor]:
    """Origins (n,3) and unit directions (n,3) for every pixel, row-major. `jitter` (n,2) in [0,1) replaces .5."""
    h, w = hw
    ys, xs = torch.meshgrid(torch.arange(h, device=device, dtype=torch.float32),
                            torch.arange(w, device=device, dtype=torch.float32), indexing='ij')
    xy = torch.stack([xs.reshape(-1), ys.reshape(-1)], -1)
    xy = xy + (jitter if jitter is not None else 0.5)
    fy = cam.focal if cam.focal_y is None else cam.focal_y
    y = (xy[:, 1] - cam.cy) / fy
    x = (xy[:, 0] - cam.cx - cam.skew * y) / cam.focal
    d = torch.stack([x, -y, -torch.ones_like(x)], -1)
    R = torch.as_tensor(np.asarray(cam.rotation), dtype=torch.float32, device=device)
    d = d @ R  # same as reference.Camera.rays: d_world = d_cam @ rotation
    d = d / d.norm(dim=-1, keepdim=True)
    o = torch.as_tensor(np.asarray(cam.origin), dtype=torch.float32, device=device).expand_as(d)
    return o, d


def crop_view(view: 'View', x0: int, y0: int, x1: int, y1: int) -> 'View':
    """The sub-window [y0:y1, x0:x1] of a view as its own view: same rays through the same pixel centres (shifted
    principal point), so a render equals the slice of the full render and costs only the window's pixels."""
    import dataclasses
    cam = dataclasses.replace(view.camera, cx=view.camera.cx - x0, cy=view.camera.cy - y0)
    return View(cam, (y1 - y0, x1 - x0))


def cycles_camera(cam: Camera, hw) -> dict:
    """Blender camera settings matching cycles_scene.py (apply inside bpy)."""
    h, w = hw
    transform = np.eye(4)
    transform[:3, :3] = np.asarray(cam.rotation).T
    transform[:3, 3] = np.asarray(cam.origin)
    return dict(sensor_fit='VERTICAL', sensor_height=36.0, lens=36.0 * cam.focal / h,
                shift_x=(w / 2 - cam.cx) / h, shift_y=(cam.cy - h / 2) / h,
                matrix_world=transform.tolist())


@dataclass
class View:
    camera: Camera
    hw: tuple[int, int]

    def rays(self, jitter=None, device='cuda'):
        return pixel_rays(self.camera, self.hw, jitter, device)
