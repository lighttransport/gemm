import unittest

import numpy as np

from server.vhuman.hair import gain


class GainTest(unittest.TestCase):
    def picture(self, hair, skin, chin=255):
        image = np.zeros((100, 100, 3), np.uint8); labels = np.zeros((100, 100), int); confidence = np.ones((100, 100))
        image[:30], labels[:30] = hair, 2
        image[30:], labels[30:] = chin, 1
        image[30:45] = skin                      # forehead: the upper quarter of the face
        return image, labels, confidence

    def test_ratio_uses_forehead_only(self):
        self.assertAlmostEqual(gain.ratio(*self.picture(188, 188), 2, 1), 1., places=5)
        self.assertAlmostEqual(gain.ratio(*self.picture(188, 255, chin=10), 2, 1), .5029, places=3)

    def test_ratio_needs_hair_and_forehead(self):
        image, labels, confidence = self.picture(100, 200)
        with self.assertRaises(ValueError):
            gain.ratio(image, labels, confidence*.5, 2, 1)

    def test_solve_inverts_the_response(self):
        rendered = lambda g: .2*g**gain.POWER
        self.assertAlmostEqual(gain.solve(rendered(2.3), rendered(1.5)), 2.3)
        with self.assertRaises(ValueError):
            gain.solve(.3, 0.)


if __name__ == '__main__':
    unittest.main()
