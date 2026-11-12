"""P5: geometry gradients. Interior terms flow through interp.surface_points (P depends on verts);
this module adds the pieces a vertex fit needs: differentiable smooth normals, a Laplacian
regulariser, a PyTorch3D soft-silhouette term (same camera conversion as
server/vhuman/reconstruction/inverse_texture.raster_view), and `GeometryFit`, which optimises
vertex positions with image + silhouette + Laplacian losses, refitting the LightRT BVH each step.
"""
from __future__ import annotations

import dataclasses
import math
import time
from pathlib import Path

import numpy as np
import torch

from . import integrator, fit as fitmod
from .camera import Camera, View
from .head import vertex_normals


def p3d_cameras(cam: Camera, hw, device):
    from pytorch3d.renderer import PerspectiveCameras
    SR = np.diag([-1., 1., -1.]) @ np.asarray(cam.rotation)
    R = torch.tensor(SR.T, dtype=torch.float32, device=device)[None]
    T = torch.tensor(-(SR @ np.asarray(cam.origin)), dtype=torch.float32, device=device)[None]
    fy = cam.focal if cam.focal_y is None else cam.focal_y
    return PerspectiveCameras(focal_length=((cam.focal, fy),), principal_point=((cam.cx, cam.cy),), R=R, T=T,
                              image_size=(tuple(hw),), in_ndc=False, device=device)


def soft_silhouette(verts: torch.Tensor, faces: torch.Tensor, view: View, sigma=1e-4, gamma=1e-4, faces_per_pixel=8):
    """Differentiable coverage (H,W) in [0,1] via PyTorch3D's SoftSilhouetteShader."""
    from pytorch3d.renderer import MeshRasterizer, MeshRenderer, RasterizationSettings, SoftSilhouetteShader, BlendParams
    from pytorch3d.structures import Meshes
    import math
    cams = p3d_cameras(view.camera, view.hw, verts.device)
    blend = BlendParams(sigma=sigma, gamma=gamma)
    settings = RasterizationSettings(image_size=tuple(view.hw), blur_radius=math.log(1.0 / 1e-4 - 1.0) * sigma,
                                     faces_per_pixel=faces_per_pixel, perspective_correct=False)
    renderer = MeshRenderer(MeshRasterizer(cameras=cams, raster_settings=settings), SoftSilhouetteShader(blend_params=blend))
    return renderer(Meshes(verts=[verts], faces=[faces]))[0, ..., 3]


def laplacian_loss(verts: torch.Tensor, faces: torch.Tensor, method='uniform'):
    from pytorch3d.loss import mesh_laplacian_smoothing
    from pytorch3d.structures import Meshes
    return mesh_laplacian_smoothing(Meshes(verts=[verts], faces=[faces]), method=method)


def uniform_laplacian(nverts: int, faces: torch.Tensor) -> torch.Tensor:
    """Dense row-normalised uniform Laplacian L = I - D^-1 A (N,N)."""
    dev = faces.device
    A = torch.zeros((nverts, nverts), device=dev)
    for a, b in ((0, 1), (1, 2), (2, 0)):
        A[faces[:, a], faces[:, b]] = 1.0
        A[faces[:, b], faces[:, a]] = 1.0
    deg = A.sum(1, keepdim=True).clamp_min(1)
    return torch.eye(nverts, device=dev) - A / deg


class GeometryFit:
    """Optimise vertex positions (plus any material/light free params) against reference images and masks.

    Parameterisation (Nicolet et al. 2021 style): displacement = M @ u with M = (I + lam_pre L)^-1 the inverse
    of a Laplacian-regularised operator (dense; fine up to ~12k vertices), so gradient steps are smooth and
    noise from the stochastic image gradient does not turn into per-vertex jitter. mode='normal' restricts u to
    a scalar along the initial vertex normals; mode='free' uses full 3-D displacements.
    """

    def __init__(self, renderer: integrator.Renderer, targets, *, free=(), lam_sil=1.0, lam_lap=1.0, sil_sigma=1e-4,
                 huber_delta=0.05, lam_pre=20.0, mode='normal', edge_samples=0, shadow_samples=0, loss='huber_tone',
                 shadow_mode='all', vert_mask=None, shadow_bounces=0):
        self.R = renderer
        self.sc = renderer.scene
        self.base = self.sc.verts.detach().clone()
        n = self.base.shape[0]
        self.normals0 = vertex_normals(self.base, self.sc.faces).detach()
        # (n,) bool: vertices allowed to move (e.g. the head but not the light quads); None = all
        self.vert_mask = None if vert_mask is None else torch.as_tensor(vert_mask, device=self.base.device).float()[:, None]
        self.mode = mode
        self.u = torch.nn.Parameter(torch.zeros((n, 1 if mode == 'normal' else 3), device=self.base.device))
        L = uniform_laplacian(n, self.sc.faces)
        self.M = torch.linalg.inv(torch.eye(n, device=L.device) + lam_pre * L) if lam_pre > 0 else None
        self.fitter = fitmod.Fitter(renderer, targets, free=list(free), huber_delta=huber_delta, loss=loss)
        self.targets = self.fitter.targets
        self.lam_sil, self.lam_lap, self.sil_sigma = lam_sil, lam_lap, sil_sigma
        self.edge_samples = edge_samples          # >0: edge-sampled primary-visibility boundary term (edges.py)
        if edge_samples:
            from .edges import EdgeSampler
            self.edge_sampler = EdgeSampler(self.sc.faces)
        self.shadow_bounces = shadow_bounces      # also the shadow-edge term at path vertices of depth 1..shadow_bounces
        self.shadow_samples = shadow_samples      # >0: secondary-visibility (shadow / occlusion edge) term at primary hits
        if shadow_samples:
            from .edges import SecondaryEdgeSampler
            self.shadow_sampler = SecondaryEdgeSampler(self.sc.faces, mode=shadow_mode)
            if self.vert_mask is not None:            # static edges seen from static points have no derivative
                self.shadow_sampler.dynamic = self.vert_mask[:, 0] > 0

    @property
    def disp(self):
        u = self.u if self.M is None else self.M @ self.u
        d = u * self.normals0 if self.mode == 'normal' else u
        return d if self.vert_mask is None else d * self.vert_mask

    def apply(self):
        """Write displaced vertices and recomputed smooth normals into the scene (differentiable)."""
        V = self.base + self.disp
        self.sc.verts = V
        self.sc.normals = vertex_normals(V, self.sc.faces)[self.sc.faces]
        return V

    def run(self, iters=100, lr_verts=2e-3, lr=0.05, spp=8, max_depth=2, sss=None, log_every=10, out_dir: Path | None = None,
            lr_final=1.0, sss_exits=1, avg_from=None, grad_sss=False):
        params = [dict(params=[self.u], lr=lr_verts)]
        if self.fitter.parameters():
            params.append(dict(params=self.fitter.parameters(), lr=lr))
        opt_adam = torch.optim.Adam(params)
        # lr_final < 1: cosine decay of every rate to lr_final x its start value. The image gradients are noisy (SSS: ~30x
        # more than diffuse shading) and Adam takes steps of ~lr whatever their size, so a constant rate random-walks.
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt_adam, lambda i: lr_final + (1 - lr_final) * 0.5 * (1 + math.cos(math.pi * min(i, iters) / max(iters, 1))))
        hist = []
        u_sum, n_avg = None, 0          # iterate averaging (Polyak): mean of u over iterations >= avg_from x iters
        t0 = time.time()
        for it in range(iters):
            opt_adam.zero_grad(set_to_none=True)
            self.fitter._push()
            V = self.apply()
            with torch.no_grad():
                self.R.refit()
            ropt = integrator.RenderOptions(spp=spp, max_depth=max_depth, batch_spp=spp, chunk_spp=spp, sss=sss, seed=it,
                                            sss_exits=sss_exits)
            total = sil_total = 0.0
            for (view, target, mask), setup in zip(self.targets, self.fitter.setups):
                if setup is not None:
                    setup()                                     # per-target lighting condition (light stage)
                img, _ = self.R.render(view, ropt)
                loss, gimg = self.fitter.loss_and_grad(img, target, mask)
                # grad_sss=False: the interior replay uses the SSS-free (diffuse-mix) surface while the loss compares SSS renders: the
                # Burley replay gradient is ~50x noisier than the diffuse one on the head (exit normals / cosines at random exit points)
                ropt_b = ropt if grad_sss or ropt.sss is None else dataclasses.replace(ropt, sss=None)
                self.R.backward(view, ropt_b, gimg, retain_graph=True)   # interior term -> self.u (through sc.verts)
                if self.edge_samples:
                    from .edges import boundary_backward
                    boundary_backward(self.R, view, gimg, self.edge_samples, ropt, seed=it, sampler=self.edge_sampler,
                                      retain_graph=True)
                if self.shadow_samples:
                    from .edges import secondary_backward
                    secondary_backward(self.R, view, gimg, self.shadow_samples, ropt, seed=it, sampler=self.shadow_sampler,
                                       retain_graph=True, bounces=self.shadow_bounces)
                total += float(loss)
                if self.lam_sil > 0:
                    cov = soft_silhouette(V, self.sc.faces, view, sigma=self.sil_sigma)
                    sil = ((cov - mask.float()) ** 2).mean()
                    (self.lam_sil * sil).backward(retain_graph=True)
                    sil_total += float(sil.detach())
            if self.lam_lap > 0:
                (self.lam_lap * laplacian_loss(V, self.sc.faces)).backward()
            self.fitter._pull()
            fitmod.sanitize_grads([self.u] + self.fitter.parameters())
            opt_adam.step()
            sched.step()
            if avg_from is not None and it >= int(avg_from * iters):
                u_sum = self.u.detach().clone() if u_sum is None else u_sum + self.u.detach()
                n_avg += 1
            hist.append(dict(iter=it, loss=total / len(self.targets), sil=sil_total / len(self.targets)))
            if log_every and (it % log_every == 0 or it == iters - 1):
                print(f'iter {it:4d} image {hist[-1]["loss"]:.5f} sil {hist[-1]["sil"]:.5f} |disp| {self.disp.detach().norm(dim=-1).mean():.5f}', flush=True)
        verts_avg = None
        with torch.no_grad():
            if u_sum is not None:
                u_last = self.u.detach().clone()
                self.u.data.copy_(u_sum / n_avg)
                verts_avg = (self.base + self.disp).detach().clone()
                self.u.data.copy_(u_last)
            self.apply()
            self.R.refit()
        return dict(history=hist, seconds=time.time() - t0, verts=self.sc.verts.detach(), verts_avg=verts_avg)
