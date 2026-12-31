"""Geometric regressions for root-locked garment draping."""
import unittest

import numpy as np

from card2strand.core.guides import clear_surface, drape_surface


def shoulder(q):
    # The front of the plane is y = z - .04.
    return .04 - q[..., 2]


def outward(q):
    return np.broadcast_to(np.array([0., -1., 1.])/np.sqrt(2.), q.shape)


class TestDrape(unittest.TestCase):
    def setUp(self):
        self.radius, self.gap = .1, .002
        self.p = np.zeros((2, 25, 3))
        self.p[..., 0] = np.array([-.035, .035])[:, None]
        self.p[..., 1] = -.04
        self.p[..., 2] = np.linspace(.09, -.055, self.p.shape[1])
        self.width = np.full(self.p.shape[:2], .0005)

    def test_disabled_is_independent_exact_copy_without_queries(self):
        def unexpected(q):
            self.fail("Disabled draping must bypass both lookups")

        for strength in (0., -1.):
            result = drape_surface(self.p, self.width, unexpected, unexpected,
                                   -1, self.gap, self.radius, strength)
            self.assertFalse(np.shares_memory(result, self.p))
            self.assertEqual(result.tobytes(), self.p.tobytes())

    def test_slope_lifts_without_forward_flare_or_crossings(self):
        original = self.p.copy()
        plain = clear_surface(self.p, self.width, shoulder, -1, self.gap, self.radius)
        result = drape_surface(self.p, self.width, shoulder, outward, -1, self.gap, self.radius)
        np.testing.assert_array_equal(self.p, original)
        np.testing.assert_array_equal(result[:, 0], original[:, 0])
        self.assertTrue((result[:, -1, 2] > original[:, -1, 2]).all())
        self.assertTrue((result[:, -1, 1] > plain[:, -1, 1]).all())
        self.assertTrue((np.diff(result[..., 2], axis=1) < 0.).all())
        for f in np.linspace(0., 1., 17):
            q = (1.-f)*result[:, :-1] + f*result[:, 1:]
            w = (1.-f)*self.width[:, :-1] + f*self.width[:, 1:]
            self.assertLessEqual((shoulder(q)+self.gap+w+q[..., 1]).max(), 1.e-14)

    def test_reversed_lining_and_mixed_winding_on_both_sides(self):
        for sign in (-1, 1):
            def normal(q):
                return np.broadcast_to(np.array([0., sign, 1.])/np.sqrt(2.), q.shape)

            def mixed(q):
                n = normal(q).copy()
                n[:, ::2] *= -1.
                return n

            p = self.p.copy()
            p[..., 1] *= -sign
            expected = drape_surface(p, self.width, shoulder, normal, sign, self.gap, self.radius)
            for normals in (lambda q: -normal(q), mixed):
                result = drape_surface(p, self.width, shoulder, normals, sign, self.gap, self.radius)
                np.testing.assert_array_equal(result, expected)
                self.assertTrue((sign*(result[..., 1]-p[..., 1]) >= 0.).all())
                self.assertTrue((sign*(result[:, -1, 1]-p[:, -1, 1]) > 0.).all())
                self.assertTrue((result[:, -1, 2] > p[:, -1, 2]).all())

    def test_uniform_scale(self):
        reference = drape_surface(self.p, self.width, shoulder, outward,
                                  -1, self.gap, self.radius, strength=.75)
        for k in (.1, 10.):
            p = k*self.p
            result = drape_surface(p, k*self.width, lambda q: k*shoulder(q/k), outward,
                                   -1, k*self.gap, k*self.radius, strength=.75)
            np.testing.assert_array_equal(result[:, 0], p[:, 0])
            np.testing.assert_allclose(result-p, k*(reference-self.p), atol=k*1.e-15, rtol=1.e-13)

    def test_quarter_segment_contact_only_queries_hit_strands(self):
        for fraction in (.25, .5, .75):
            z = (1.-fraction)*self.p[0, 16, 2] + fraction*self.p[0, 17, 2]

            def narrow(q):
                hit = (np.abs(q[..., 2]-z) < 1.e-8) & (q[..., 0] < 0.)
                return np.where(hit, .05, -np.inf)

            def missing(q):
                np.testing.assert_array_equal(q, self.p[:1])
                return np.zeros_like(q)

            result = drape_surface(self.p, self.width, narrow, missing, -1, self.gap, self.radius)
            np.testing.assert_array_equal(result[1], self.p[1])
            np.testing.assert_array_equal(result[..., ::2], self.p[..., ::2])
            np.testing.assert_allclose(result[0, 16:18, 1], -.0525)

    def test_lateral_roll_push_cap_and_root_ramp(self):
        def panel(q):
            return np.full(q.shape[:2], .2)

        def lateral(q):
            return np.broadcast_to([1., 0., 0.], q.shape)

        result = drape_surface(self.p, self.width, panel, lateral, -1, self.gap, self.radius)
        delta = result-self.p
        length = np.linalg.norm(delta, axis=2)
        arc = self.p[:, :1, 2]-self.p[..., 2]
        np.testing.assert_allclose(length, .85*self.radius*np.minimum(1., arc/(.28*self.radius))**2)
        self.assertTrue((delta[:, 1:, 0] > 0.).all())
        self.assertTrue((-delta[..., 1] >= .35*length).all())

    def test_noisy_downward_normals_are_smoothed_and_clamped(self):
        def noisy(q):
            n = np.broadcast_to([.6, -.48, -.64], q.shape).copy()
            n[:, ::2, 0] *= -1.
            return n

        result = drape_surface(self.p, self.width, shoulder, noisy, -1, self.gap, self.radius)
        delta = result-self.p
        np.testing.assert_allclose(delta[:, 3:-3, 0], 0., atol=1.e-15)
        self.assertTrue((delta[:, -1, 1] < 0.).all())
        self.assertTrue((delta[..., 2] >= -.2*np.linalg.norm(delta, axis=2)).all())


if __name__ == "__main__":
    unittest.main()
