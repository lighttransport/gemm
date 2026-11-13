"""CPU unit tests for fit.Reparam (sigmoid / log / bounded round trips and gradient routing)."""
import unittest

import numpy as np
import torch

from diffrt.fit import Reparam, to_tone


class TestReparam(unittest.TestCase):
    def test_round_trips(self):
        t = torch.tensor([[0.3, 0.6, 0.9]])
        for kind, bounds in (('sigmoid', None), ('log', None), ('direct', None), ('bounded', (0.1, 2.0))):
            rp = Reparam(t.clone(), slice(None), kind, bounds)
            np.testing.assert_allclose(rp.value().detach().numpy(), t.numpy(), atol=1e-5, err_msg=kind)

    def test_bounded_stays_in_box(self):
        t = torch.tensor([[0.5]])
        rp = Reparam(t.clone(), slice(None), 'log', (0.2, 0.8))
        with torch.no_grad():
            rp.latent.fill_(50.0)
            self.assertLessEqual(float(rp.value()), 0.8 + 1e-6)
            rp.latent.fill_(-50.0)
            self.assertGreaterEqual(float(rp.value()), 0.2 - 1e-6)

    def test_gradient_through_value(self):
        t = torch.tensor([[0.25]])
        rp = Reparam(t.clone(), slice(None), 'sigmoid')
        v = rp.value()
        v.sum().backward()
        expected = 0.25 * 0.75   # d sigmoid / d latent at p=.25
        self.assertAlmostEqual(float(rp.latent.grad), expected, places=5)

    def test_tone(self):
        x = torch.tensor([0.0, 0.5, 1.0])
        y = to_tone(x)
        self.assertTrue(torch.all(y[1:] > y[:-1]))
        self.assertAlmostEqual(float(y[2]), 1.0, places=5)


class TestShaderCompileSwitch(unittest.TestCase):
    """`openpbr.set_compiled` swaps the per-direction shader and always restores the eager one."""

    def test_swap_and_restore(self):
        from diffrt.shading import openpbr
        self.assertIs(openpbr.eval_bsdf, openpbr._eval_bsdf_eager)
        try:
            self.assertTrue(openpbr.set_compiled(True))
            self.assertIsNot(openpbr.eval_bsdf, openpbr._eval_bsdf_eager)   # compiled wrapper installed
            self.assertIs(openpbr.set_compiled(True), True)                # idempotent (reuses the wrapper)
        finally:
            self.assertFalse(openpbr.set_compiled(False))
        self.assertIs(openpbr.eval_bsdf, openpbr._eval_bsdf_eager)


if __name__ == '__main__':
    unittest.main()
