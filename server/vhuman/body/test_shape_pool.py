import unittest

import numpy as np

from . import shape_pool


class ShapePoolTest(unittest.TestCase):
    def test_pose_stays_and_shape_is_averaged(self):
        params = np.arange(204, dtype=np.float32)
        other = {"model_params": list(np.zeros(204)), "shape": [3.0] * 45}
        out, shape = shape_pool.pool(params, np.ones(45, np.float32), [other])
        np.testing.assert_array_equal(out[:136], params[:136])
        np.testing.assert_allclose(out[136:], params[136:] / 2)
        np.testing.assert_allclose(shape, 2)
        self.assertEqual(params[200], 200)          # the input is not changed

    def test_no_other_photo_changes_nothing(self):
        params = np.arange(204, dtype=np.float32)
        out, shape = shape_pool.pool(params, np.ones(45, np.float32), [])
        np.testing.assert_array_equal(out, params)
        np.testing.assert_array_equal(shape, 1)

    def test_non_finite_estimate_is_rejected(self):
        bad = {"model_params": [float("nan")] * 204, "shape": [0.0] * 45}
        with self.assertRaisesRegex(ValueError, "finite"):
            shape_pool.pool(np.zeros(204, np.float32), np.zeros(45, np.float32), [bad])

    def test_a_larger_body_moves_the_camera_back(self):
        rng = np.random.default_rng(3)
        before = rng.uniform((-.4, 0, -.2), (.4, 1.7, .2), (2000, 3))
        t = np.array([.1, .9, 4.0])
        np.testing.assert_allclose(shape_pool.camera(before, t, before), t, atol=1e-6)
        # Scaling body and camera distance together shows the same picture.
        np.testing.assert_allclose(shape_pool.camera(before, t, before * 1.1), 1.1 * t, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
