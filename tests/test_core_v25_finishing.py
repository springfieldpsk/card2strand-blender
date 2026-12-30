"""Synthetic scalp, band and distal bend checks for the v2.5 finishing controls."""
from dataclasses import replace
import unittest

import numpy as np

from card2strand.core.braid import band_card, band_panel, weave
from card2strand.core.crown import (comb_dome, fit_dome, frame, sample_crown_color,
                                    splice_roots, temple_arc)
from card2strand.core.regions import head_layout
from card2strand.core.silhouette import tail_shape
from tests.test_core_regions import ribbons


def directions(lon, lat):
    return np.stack(np.broadcast_arrays(np.sin(lon)*np.cos(lat), np.sin(lat),
                                         np.cos(lon)*np.cos(lat)), axis=-1)


def plait(**options):
    path = np.array([[0., -.12, .18], [0., -.12, -.22]])
    return weave([path], width=.02, pitch=.053, per_path=450, seed=4,
                 head_radius=.10, variation=.8, **options)


class FinishingV25Tests(unittest.TestCase):
    def setUp(self):
        self.layout = head_layout(ribbons())
        self.radius = self.layout.radius
        self.axes = fit_dome(self.layout)
        self.origin = np.array([0., 0., .30*self.radius])
        self.lon = np.linspace(-.8, .8, 100)[:, None]
        phi = np.linspace(-.32, -1.22, 28)[None, :]
        self.paths = directions(self.lon, phi)*self.axes*1.02 + self.origin

    def dome(self, **options):
        return comb_dome(self.layout, count=450, steps=28, seed=59, main=self.paths,
                         softness=.95, temples=.9, **options)

    def assertSameArrays(self, a, b):
        self.assertEqual(a.keys(), b.keys())
        for key in a:
            self.assertEqual(a[key].shape, b[key].shape)
            self.assertEqual(a[key].dtype, b[key].dtype)
            self.assertTrue(a[key].tobytes() == b[key].tobytes(), key)

    def test_zero_controls_preserve_legacy_streams(self):
        # Check all bytes against omitted arguments, plus representative
        # v2.4 samples with tolerance for platform-specific trig rounding.
        a, b = self.dome(), self.dome(part_depth=0.)
        self.assertSameArrays(a, b)
        np.testing.assert_allclose(a["positions"][225, 8],
                                   [.0033057086593, -.0121373717892, .1334967112574])
        np.testing.assert_allclose(a["tone"][[0, 225, 449], [3, 8, 17]],
                                   [.81288233285, .93975048147, .66307865001])
        args = (self.paths, self.radius, .9, 11)
        dest, take = splice_roots(a, *args, softness=.95)
        result = splice_roots(b, *args, softness=.95, part_depth=0.)
        np.testing.assert_array_equal(result, (dest, take))
        self.assertSameArrays(a, b)
        np.testing.assert_array_equal(take[:5], [13, 12, 79, 49, 59])
        np.testing.assert_allclose(a["positions"][dest[0], 12],
                                   [-.0499076698991, -.0048120641147, .1135984010856])
        legacy = plait()
        self.assertSameArrays(legacy, plait(end_stagger=0.))
        np.testing.assert_allclose(legacy["positions"][225, 8],
                                   [-.0020426653471, -.1203742828607, .1624175824176])
        np.testing.assert_allclose(legacy["width"][[0, 225, 449], [3, 8, 17]],
                                   [.39498694339, .71831499201, .85964073368])

    def test_spatial_colour_wraps_and_blends_with_root_median(self):
        main = directions(self.lon, np.linspace(-.4, .4, 7)[None, :])*self.axes + self.origin
        colors = np.where(main[..., :1] < 0., [.9, .16, .1], [.1, .26, .9])
        colors[:, 5:] = 5.  # Ends must not influence either field.
        lon = np.linspace(-np.pi, np.pi, 401)[None, :]
        lat = np.array([0., .48, np.pi/2])[:, None]
        query = directions(lon, lat)*self.axes + self.origin

        def sample(strength, scale=1.):
            return sample_crown_color(query*scale, main*scale, colors, self.axes*scale,
                                      self.radius*scale, strength=strength)

        flat, local = sample(0.), sample(1.)
        median = np.median(colors[:, :5], axis=(0, 1)).astype(np.float32)
        np.testing.assert_array_equal(flat, np.broadcast_to(median, query.shape))
        self.assertEqual(local.dtype, np.float32)
        self.assertTrue(np.isfinite(local).all() and (local >= 0.).all())
        np.testing.assert_allclose(local[0, 150], colors[0, 0], atol=.02)
        np.testing.assert_allclose(local[0, 250], colors[-1, 0], atol=.02)
        self.assertLess(np.abs(np.diff(local, axis=1)).max(), .03)
        np.testing.assert_allclose(local[:, 0], local[:, -1], atol=1.e-6)
        self.assertLess(np.ptp(local[-1], axis=0).max(), 1.e-6)
        np.testing.assert_allclose(sample(.4), .6*flat+.4*local, atol=1.e-7)
        np.testing.assert_allclose(sample(1., .17), local, atol=1.e-7)
        for missing in (main[:0], main-[0., 0., 2.]):
            np.testing.assert_array_equal(
                sample_crown_color(query, missing, colors, self.axes, self.radius), flat)

    def test_part_follows_sweep_and_preserves_binding_at_scale(self):
        options = dict(count=1000, steps=28, seed=7, parting=.23, softness=.95, temples=.9)
        old = comb_dome(self.layout, **options)
        cap = comb_dome(self.layout, part_depth=.65, **options)
        # The part begins behind the front lip. Steps 11–14 sample phi ≈ -.04 to .44.
        lip = np.s_[485:515, 3:5]
        np.testing.assert_array_equal(cap["tone"][lip], old["tone"][lip])
        np.testing.assert_allclose(cap["positions"][lip], old["positions"][lip], atol=1.e-12)
        centre = np.s_[485:515, 11:15]
        outer = np.s_[200:300, 11:15]
        self.assertLess(cap["tone"][centre].mean(), .91*old["tone"][centre].mean())
        self.assertLess(cap["tone"][centre].mean(), cap["tone"][outer].mean())
        np.testing.assert_allclose(cap["tone"][outer], old["tone"][outer])
        self.assertLess(cap["positions"][centre][..., 2].mean(),
                        old["positions"][centre][..., 2].mean())
        tri = cap["support"]
        np.testing.assert_allclose(cap["local"] @ frame(tri)+tri[0], cap["positions"], atol=1.e-12)
        scaled = head_layout([replace(c, vertices=c.vertices*.25, length_m=c.length_m*.25)
                              for c in ribbons()])
        small = comb_dome(scaled, part_depth=.65, **options)
        np.testing.assert_allclose(small["positions"], cap["positions"]*.25, atol=1.e-12)
        np.testing.assert_array_equal(small["tone"], cap["tone"])

    def test_pinned_bridges_reduce_root_gap_without_kinks(self):
        def gaps(depth):
            cap = self.dome(part_depth=depth)
            dest, take = splice_roots(cap, self.paths, self.radius, .9, 11,
                                      softness=.95, part_depth=depth)
            p = cap["positions"][dest]-self.paths[take, :1]
            d = np.diff(p, axis=1)
            h = np.linalg.norm(d, axis=2)
            tangent = d/h[..., None]
            k = 2*self.radius*np.linalg.norm(np.diff(tangent, axis=1), axis=2)/(h[:, 1:]+h[:, :-1])
            self.assertLess(k.max(), 8./.95)
            # Closest point on each segment avoids quantising the pivot to a knot.
            f = np.clip(-(d*p[:, :-1]).sum(2)/h**2, 0., 1.)
            return np.linalg.norm(p[:, :-1]+f[..., None]*d, axis=2).min(1)

        old, pinned = gaps(0.), gaps(.65)
        self.assertGreaterEqual(len(pinned), len(old))
        self.assertLess(pinned.mean(), old.mean())
        self.assertGreater((pinned < .002).mean(), (old < .002).mean())

    def test_band_identity_and_temple_clearance(self):
        self.assertIsNone(band_card(self.layout))
        self.assertIsNone(band_panel(self.layout))
        a = np.linspace(-1.55, 1.55, 90)
        arch = np.column_stack([np.sin(a), -.51*np.cos(a), .3+np.cos(a)])
        card = replace(self.layout.main[0], vertices=arch*self.radius, source_indices=np.arange(len(a)))
        self.layout.cap.append(card)
        self.assertIs(band_card(self.layout), card)
        np.testing.assert_array_equal(band_panel(self.layout), card.vertices/self.radius)
        phi = np.array([[-.44, -.20, .45]])
        args = (phi, np.ones((1, 1)), np.ones(3), arch, 1.)
        old, new = temple_arc(*args), temple_arc(*args, part_depth=.65)
        np.testing.assert_array_equal(old, temple_arc(*args, part_depth=0.))
        self.assertGreater(new[0, 1], old[0, 1])
        self.assertLessEqual((new-old).max(), .045*.65+1.e-12)
        self.assertEqual(new[0, 2], 0.)

    def test_staggered_plait_keeps_all_crossings_and_tucks_ends(self):
        old, data = plait(), plait(end_stagger=.75)
        self.assertSameArrays(data, plait(end_stagger=.75))
        p = data["positions"]
        self.assertEqual(p.shape, old["positions"].shape)
        self.assertGreater(np.linalg.norm(np.diff(p, axis=1), axis=2).min(), 1.e-5)
        self.assertTrue((data["width"] > 0.).all())
        for j in (0, -1):
            self.assertGreater(np.ptp(p[:, j, 2]), .003)
            self.assertGreater(p[:, j, 1].mean(), old["positions"][:, j, 1].mean()+.002)
            self.assertTrue((data["width"][:, j] < old["width"][:, j]).all())

        def crossings(points, ply):
            events = []
            for other in ((ply+1) % 3, (ply+2) % 3):
                d = points[ply::3].mean(0)-points[other::3].mean(0)
                ix = np.flatnonzero(np.diff(np.sign(d[:, 0])))
                events.extend((j, other, np.sign(d[j, 1])) for j in ix)
            return [(other, sign) for _, other, sign in sorted(events)]

        for ply in range(3):
            sequence = crossings(p, ply)
            self.assertGreater(len(sequence), 20)
            self.assertEqual(sequence, crossings(old["positions"], ply))
            self.assertTrue((np.diff([sign for _, sign in sequence]) != 0).all())

    def test_curl_fades_out_on_tight_hooks(self):
        t = np.linspace(0., 1., 28)[None, :]
        a = np.array([3., 8., 9.])[:, None]*t
        p = np.stack([np.zeros_like(a), 1-np.cos(a), -np.sin(a)], axis=2)
        p = np.vstack([p, np.stack([0*t, t, -t], axis=2)])
        delta = tail_shape(p, p, np.zeros((28, 3)), t, np.zeros((4, 1)), 0., .65)
        np.testing.assert_array_equal(delta[:, :10], 0.)
        self.assertGreater(np.linalg.norm(delta[0, -1]), .03)
        self.assertLess(np.linalg.norm(delta[1, -1]), .03)
        np.testing.assert_array_equal(delta[2:], 0.)
