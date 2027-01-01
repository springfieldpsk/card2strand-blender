import unittest

import numpy as np

from card2strand.core.guides import clear_surface, comb, detour, limit_bends, restore_length
from card2strand.core.pigment import calibrate


class TestGroom(unittest.TestCase):
    def setUp(self):
        self.paths = np.zeros((2, 28, 3))
        self.paths[:, :, 2] = np.linspace(.1, -.2, 28)
        self.paths[1, :, 0] = .4
        self.ids = np.arange(len(self.paths))

    def test_open_guide_locality_lengths_and_roots(self):
        q = self.paths
        guide = np.array([[0, 0, .1], [0, 0, 0], [.1, 0, -.2]])
        p = comb(q, self.ids, 1., [guide])
        self.assertGreater(p[0, -1, 0], .07)
        np.testing.assert_array_equal(p[1], q[1])
        np.testing.assert_array_equal(p[:, 0], q[:, 0])
        np.testing.assert_allclose(np.linalg.norm(np.diff(p, axis=1), axis=2),
                                   np.linalg.norm(np.diff(q, axis=1), axis=2))
        with self.assertRaises(ValueError):
            comb(q, self.ids, .5, [np.zeros((2, 3))])

    def test_auto_preserves_rotation(self):
        p = self.paths
        p[1, :, 0] = np.linspace(0., .03, 28)
        rot = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
        a = comb(p, [0, 0], .4)
        b = comb(p @ rot + 3, [0, 0], .4)
        self.assertGreater(a[0, -1, 0], .001)
        np.testing.assert_allclose(a @ rot + 3, b)

    def test_narrow_interior_obstacle_and_mirror(self):
        # All the control points miss the panel. The segment midpoint hits.
        z = self.paths[0, 19:21, 2].mean()
        def surface(p):
            return np.where(np.abs(p[..., 2]-z) < .0001, .02, -np.inf)
        for sign in (-1, 1):
            p = clear_surface(self.paths, np.full((2, 28), .0003), surface, sign, .002, .10)
            self.assertGreaterEqual(sign*p[0, 19:21, 1].mean(), .02229)
            np.testing.assert_array_equal(p[:, 0], self.paths[:, 0])

    def test_side_exit_and_length_bound(self):
        q = self.paths
        q[0, :, 0] = .03
        def surface(p):
            return np.where((p[..., 2] < -.16) & (p[..., 0] < .055), .08, -np.inf)
        p = detour(q, surface, -1, .002, .1, -.05)
        self.assertGreater(p[0, -1, 0], .055)
        p = restore_length(q, p)
        self.assertLess(np.linalg.norm(np.diff(p[0], axis=0), axis=1).sum(), .305)
        np.testing.assert_array_equal(q[:, 0], p[:, 0])
        p[0, -1] = p[0, -3]
        p = limit_bends(q, p)
        self.assertLess(p[0, -1, 2], p[0, -2, 2])

    def test_neutral_and_chromatic(self):
        rgb = np.array([[.18]*3, [.16]*3, [.32, .15, .19], [0]*3], np.float32)
        original = rgb.copy()
        result, pigment = calibrate(rgb)
        self.assertTrue(np.isfinite(result).all())
        self.assertEqual(np.ptp(result[0]), 0)
        self.assertGreater(np.ptp(result[2]), np.ptp(rgb[2]))
        self.assertEqual(pigment, 0.)
        np.testing.assert_array_equal(rgb, original)
        np.testing.assert_allclose(calibrate(rgb, strength=0.)[0], original, atol=1e-7)
        np.testing.assert_allclose(calibrate(rgb, ev=-1.)[0], result/2)
        self.assertGreater(calibrate([.04, .07, .7])[1], .9)
        self.assertEqual(np.ptp(calibrate([.04, .07, .7], saturation=0.)[0]), 0.)

    def test_region_tint_is_not_neutralized(self):
        rgb = np.repeat([[.33, .33, .33], [.41, .41, .41], [.1, .1, .25]], 12, axis=0)
        regions = np.array([0, 1, 2])
        base = calibrate(rgb)[0]
        result = calibrate(rgb, regions=regions)[0]
        self.assertGreater(result[0, 0], base[0, 0])
        np.testing.assert_allclose(result[-1], base[-1])
