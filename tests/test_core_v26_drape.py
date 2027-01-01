"""Geometric regressions for root-locked draping and residual clearance."""
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np

import card2strand
from card2strand.core.crown import frame
from card2strand.core.guides import clear_surface, drape_surface

# Exercise the bind code without importing Blender or leaving fake modules installed.
with patch.object(card2strand, "blender_ops", create=True), patch.dict(
        sys.modules, {name: Mock() for name in ("bpy", "mathutils.bvhtree", "mathutils.geometry")}):
    from card2strand.blender_ops.clearance import avoid
    from card2strand.blender_ops.live_groom import _clear_crown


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
            def normal(q, _sign=sign):
                return np.broadcast_to(np.array([0., _sign, 1.])/np.sqrt(2.), q.shape)

            def mixed(q, _normal=normal):
                n = _normal(q).copy()
                n[:, ::2] *= -1.
                return n

            p = self.p.copy()
            p[..., 1] *= -sign
            expected = drape_surface(p, self.width, shoulder, normal, sign, self.gap, self.radius)
            for normals in (lambda q, _normal=normal: -_normal(q), mixed):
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
            result = drape_surface(p, k*self.width, lambda q, _k=k: _k*shoulder(q/_k), outward,
                                   -1, k*self.gap, k*self.radius, strength=.75)
            np.testing.assert_array_equal(result[:, 0], p[:, 0])
            np.testing.assert_allclose(result-p, k*(reference-self.p), atol=k*1.e-15, rtol=1.e-13)

    def test_quarter_segment_contact_only_queries_hit_strands(self):
        for fraction in (.25, .5, .75):
            z = (1.-fraction)*self.p[0, 16, 2] + fraction*self.p[0, 17, 2]

            def narrow(q, _z=z):
                hit = (np.abs(q[..., 2]-_z) < 1.e-8) & (q[..., 0] < 0.)
                return np.where(hit, .05, -np.inf)

            def missing(q):
                np.testing.assert_array_equal(q, self.p[:1])
                return np.zeros_like(q)

            result = drape_surface(self.p, self.width, narrow, missing, -1, self.gap, self.radius)
            np.testing.assert_array_equal(result[1], self.p[1])
            np.testing.assert_array_equal(result[..., ::2], self.p[..., ::2])
            np.testing.assert_allclose(result[0, 16:18, 1], -.0525)

        # On long locks only a local section contributes to the drape. A
        # constant normal should yield identical offsets on the sparse path.
        long = np.tile(self.p[:, :1], (5, 125, 1))
        long[..., 2] = np.linspace(.09, -.055, 125)
        width = np.full(long.shape[:2], .0005)
        masks = []

        def masked(q, *, mask):
            masks.append(mask)
            return outward(q)

        expected = drape_surface(long, width, shoulder, outward, -1, self.gap, self.radius)
        actual = drape_surface(long, width, shoulder, masked, -1, self.gap, self.radius,
                               masked_normals=True)
        np.testing.assert_array_equal(actual, expected)
        self.assertTrue(masks[0][:, -1].all() and not masks[0][:, 0].any())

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


class Sphere:
    """Analytic surface queries for constant-width test strands."""

    def __init__(self, center, radius):
        self.center, self.radius = np.asarray(center), radius
        self.lo, self.hi = self.center-radius, self.center+radius
        self.tree = self

    def grazing(self, paths, widths=None, margin=0.):
        a = paths[:, :-1]-self.center
        d = np.diff(paths, axis=1)
        t = np.clip(-(a*d).sum(2) / (d*d).sum(2), 0., 1.)
        inner = np.linalg.norm(a + t[..., None]*d, axis=2).min(1)
        outer = np.linalg.norm(paths-self.center, axis=2).max(1)
        pad = 0. if widths is None else widths[:, 0]+margin
        return (inner <= self.radius+pad) & (outer >= self.radius-pad)

    crossings = grazing

    def surface_normals(self, points, *, nearest):
        v = points-self.center
        normals = v/np.linalg.norm(v, axis=1, keepdims=True)
        nearest[:] = self.center + self.radius*normals
        return normals

    def ray_cast(self, origin, direction, length):
        v = origin-self.center
        b = np.dot(v, direction)
        disc = b*b - np.dot(v, v) + self.radius**2
        t = -b-np.sqrt(disc) if disc >= 0. else np.inf
        return None, None, None, t if 0. <= t <= length else None

    def nearest_escape(self, paths, widths, margin):
        return np.broadcast_to([0., 0., 1.], (len(paths), 3))


class TestResidualClearance(unittest.TestCase):
    def assert_no_folds(self, paths):
        d = np.diff(paths, axis=1)
        self.assertTrue(((d[:, 1:]*d[:, :-1]).sum(2) > 0.).all())

    def test_side_locks_clear_both_sides_of_ear_and_keep_roots(self):
        for scale in (.1, 1., 10.):
            face = Sphere(scale*np.array([.095, .01, .025]), .012*scale)
            p = np.empty((4, 25, 3), np.float32)
            p[..., 0] = np.array([.091, .119, .101, .106])[:, None]
            p[..., 1] = .01
            p[..., 2] = np.linspace(.095, -.045, p.shape[1])
            p *= scale
            widths = np.full(p.shape[:2], .00035*scale)
            np.testing.assert_array_equal(face.crossings(p), [True, False, True, True])
            q = avoid(p.copy(), widths, .1*scale, .001*scale, face, None, 0.)
            self.assertFalse(face.crossings(q).any())
            self.assertEqual(q[:, 0].tobytes(), p[:, 0].tobytes())
            self.assertEqual(q[1].tobytes(), p[1].tobytes())
            self.assert_no_folds(q)
            with patch.object(face, "surface_normals", side_effect=AssertionError):
                again = avoid(q, widths, .1*scale, .001*scale, face, None, 0.)
            self.assertEqual(again.tobytes(), q.tobytes())

    def test_thin_contact_between_knot_and_midpoint(self):
        face = Sphere([.095, .01, .0275], .0005)
        p = np.empty((1, 15, 3))
        p[..., :2] = [.095, .01]
        p[..., 2] = np.linspace(.1, -.04, p.shape[1])
        widths = np.full(p.shape[:2], .00035)
        self.assertTrue(face.crossings(p).all())
        for samples in (p, .5*(p[:, 1:]+p[:, :-1])):
            self.assertGreater(np.linalg.norm(samples-face.center, axis=2).min(),
                               face.radius + widths.max() + .001)
        q = avoid(p, widths, .1, .001, face, None, 0.)
        self.assertFalse(face.crossings(q).any())
        self.assertEqual(q[:, 0].tobytes(), p[:, 0].tobytes())
        self.assert_no_folds(q)

    def test_successful_front_pass_is_bit_identical(self):
        p = np.zeros((1, 25, 3), np.float32)
        p[..., 1] = -.04
        p[..., 2] = np.linspace(.09, -.055, p.shape[1])
        widths = np.full(p.shape[:2], .0005)
        expected = clear_surface(p, widths, shoulder, -1, .002, .1)
        self.assertNotEqual(expected.tobytes(), p.tobytes())
        face = Mock()
        face.sample.return_value = shoulder
        face.crossings.return_value = np.array([False])
        q = avoid(p, widths, .1, .002, face, None, 0.)
        face.surface_normals.assert_not_called()
        self.assertEqual(q.tobytes(), expected.tobytes())

    def test_crown_arch_expands_only_after_rigid_shifts_fail(self):
        skull = Sphere([0., 0., .03], .1)
        angle = np.linspace(-np.pi/2, np.pi/2, 33)
        unit = np.stack([np.sin(angle), np.zeros_like(angle), np.cos(angle)], axis=1)
        # Both ends penetrate, but even the largest downward trial leaves
        # the top outside. No constant trial can clear either full arch.
        depths = np.array([.001, .005])[:, None]
        rho = .1 + .006*np.cos(angle)**2 - depths*np.sin(angle)**2
        arches = skull.center + rho[..., None]*unit
        clear = skull.center + .12*unit
        cap = skull.center + .1003*np.stack([np.sin(.1*angle), np.zeros_like(angle),
                                            np.cos(.1*angle)], axis=1)
        support = np.array([[0., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
        basis = frame(support)
        for extra in ([], list(arches)):
            p = np.stack([clear, cap, clear, *extra])
            local = (p @ basis.T).astype('f')
            initial = local.copy()
            widths = np.full(p.shape[:2], .00025)
            trace = dict(crown_coord=local, crown_support=support, strand_radii=widths)
            obj = Mock()
            attr = Mock()
            obj.data.attributes = {"crown_coord": attr}
            self.assertTrue(_clear_crown(obj, p, trace, 1, np.zeros(3), np.eye(3), .1, [skull]))
            np.testing.assert_array_equal(attr.data.foreach_set.call_args.args[1], local.ravel())
            # Main, rigid-only and already-safe rows must match the legacy write exactly.
            expected = initial[:3].copy()
            expected[1] += np.array([0., 0., .003*.1]) @ basis.T
            self.assertEqual(local[:3].tobytes(), expected.tobytes())
            q = local @ basis
            self.assertFalse(skull.grazing(q[1:], widths[1:], margin=.00015).any())
            self.assert_no_folds(q)
            if extra:
                expected = initial[3:].copy()
                expected += (np.array([.002, .007])[:, None, None]*unit) @ basis.T
                np.testing.assert_array_equal(local[3:], expected)


if __name__ == "__main__":
    unittest.main()
