import unittest

import numpy as np

from .agentic.uika_render import render
from .agentic.uika_motion import motion_camera
from .reconstruction.uika_prior import fit_identity


class TestUIKA(unittest.TestCase):
    def test_composite(self):
        gs = dict(xyz=np.array([[0., 0., 0.], [0., 0., .1]]),
                  rotation=np.array([[1., 0., 0., 0.]]*2),
                  opacity=np.array([[.5], [.5]]), scaling=np.full((2, 3), .01),
                  shs=np.array([[0., 0., 1.], [1., 0., 0.]]))
        result = render(gs, 0, 33, 'cpu')
        np.testing.assert_allclose(result[16, 16], [2/3, 0, 1/3, .65+.1/3, .75], atol=1e-5)

    def test_motion_camera(self):
        matrix = np.eye(4)
        matrix[2, 3] = .75
        frame = dict(w=128, h=128, fl_x=256, fl_y=256, cx=64, cy=64, transform_matrix=matrix)
        cam = motion_camera(frame, 64)
        gs = dict(xyz=np.array([[.05, -.02, 0.]]), scaling=np.array([[.02, .01, .01]]),
                  opacity=np.array([[.7]]), rotation=np.array([[1., 0., 0., 0.]]),
                  shs=np.array([[.1, .2, .3]]))
        result = render(gs, 0, 64, 'cpu', camera=cam)
        np.testing.assert_allclose(result, render(gs, 0, 64, 'cpu'))
        tensor = render(gs, 0, 64, 'cpu:0', camera=cam)
        for samples in (result, tensor):
            samples[:, :, :4] *= samples[:, :, 4:]
        np.testing.assert_allclose(result, tensor, atol=1e-6)
        with self.assertRaises(ValueError):
            motion_camera(dict(frame, h=96), 64)
        with self.assertRaises(ValueError):
            render(gs, 15, 64, 'cpu', camera=cam)

    def test_identity(self):
        eyes = np.array([[-.03, 0, 0], [.03, 0, 0]])
        v = np.zeros((300, 3))
        basis = np.zeros((1, 300, 3))
        basis[:, :, 0] = .002
        data = dict(template_vertex_positions=v, template_joint_positions=np.vstack([eyes, eyes]),
                    vertex_identity_basis=basis)
        gs = dict(template=eyes, xyz=basis[0], offset=basis[0], opacity=np.ones(300),
                  vertex_ids=np.zeros((300, 3), dtype=int))
        masks = dict(left_eyeball=[0], right_eyeball=[1], left_ear=[0], right_ear=[0],
                     forehead=[0], face=[0], nose=[0])
        self.assertGreater(fit_identity(data, gs, masks)[0], .9)
        self.assertEqual(fit_identity(data, gs, masks, control=True)[0], 0.)
        gs['opacity'][:] = 0
        with self.assertRaises(ValueError):
            fit_identity(data, gs, masks)
