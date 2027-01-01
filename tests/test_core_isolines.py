"""The source may be coarse, UV-split or contain opposing face windings."""
from __future__ import annotations

import unittest

import numpy as np

from card2strand.core.fringe_layers import FringeLayers, layer_fringe
from card2strand.core.geometry import classify_hair_islands
from card2strand.core.isoline import trace_isolines


class IsolineTests(unittest.TestCase):
    def setUp(self):
        self.vertices = np.array([[-.025, 0., .1], [.025, 0., .1],
                                  [-.025, -.01, -.1], [.025, -.01, -.1]], np.float32)
        self.faces = np.array([[0, 2, 1], [1, 2, 3]], np.int32)
        self.uv = np.array([[0., 1.], [1., 1.], [0., 0.], [1., 0.]], np.float32)
        self.center = np.array([0., .07, .06])

    def cards(self, uv, **kw):
        return classify_hair_islands(self.vertices, self.faces, uv, None, None, self.center,
                                     min_tris=1, **kw)[0]

    def trace(self, cards, **kw):
        return trace_isolines(cards, self.center, count=201, steps=28, seed=89,
                              min_length=.02, **kw)

    def test_coarse_card_resampled_without_duplicate_anchors(self):
        r = self.trace(self.cards(self.uv))
        self.assertEqual(r["axes"], {"U": 1})
        self.assertEqual(r["positions"].shape, (201, 28, 3))
        self.assertTrue(np.all(np.diff(r["positions"][..., 2], axis=1) < -.007))
        np.testing.assert_allclose(np.ptp(r["strand_uvs"][..., 0], axis=1), 0, atol=1.e-6)
        a, b, c = (self.vertices[r[name]] for name in ("edge_a", "edge_b", "face_c"))
        edge = a + (b - a) * r["edge_t"][..., None]
        np.testing.assert_allclose(edge + (c - edge) * r["face_t"][..., None],
                                   r["positions"], atol=1.e-7)

    def test_rotated_axis_winding_and_reversal(self):
        ref = self.trace(self.cards(self.uv))
        self.faces[1] = self.faces[1, ::-1]
        rev = self.trace(self.cards(self.uv[:, ::-1]), reverse=True)
        self.assertEqual(rev["axes"], {"V": 1})
        np.testing.assert_allclose(ref["positions"], rev["positions"][:, ::-1], atol=1.e-6)

    def test_flow_without_uv_and_split_index_mapping(self):
        indices = np.array([18, 2, 47, 9], np.int32)
        ref = self.trace(self.cards(self.uv))
        r = self.trace(self.cards(None, flow=self.uv[:, 0], source_indices=indices))
        self.assertNotIn("strand_uvs", r)
        np.testing.assert_array_equal(r["positions"], ref["positions"])
        for key in ("edge_a", "edge_b", "face_c"):
            np.testing.assert_array_equal(r[key], indices[ref[key]])

    def test_missing_or_degenerate_coordinates_rejected(self):
        for uv in (None, np.zeros_like(self.uv)):
            with self.assertRaises(ValueError):
                self.trace(self.cards(uv))

    def test_layered_fringe_local_and_pinned(self):
        points = self.trace(self.cards(self.uv))["positions"] - self.center
        spec = FringeLayers((-.04, -.14, -.2), (0., -.02, .1))
        delta, width, tone, fuzz, layers = layer_fringe(points, spec)
        np.testing.assert_array_equal(delta[:, 0], 0.)
        np.testing.assert_array_equal(delta[layers < 0], 0.)
        self.assertTrue((layers >= 0).any() and (layers < 0).any())
        self.assertTrue((width > 0.).all() and (tone > 0.).all() and (fuzz >= 0.).all())

    def test_one_shared_seam_is_not_a_back_shell(self):
        from tests.test_core_algorithm import _make_strip_card

        v, f, uv = _make_strip_card(0., -.10, .1, .20, .05)
        points = np.vstack([v, v + [.05, 0., 0.]])
        faces = np.vstack([f, f[:, ::-1] + len(v)])
        cards, report = classify_hair_islands(
            points, faces, np.vstack([uv, uv]), None, None, self.center,
            require_paired_boundary=True)
        self.assertEqual(len(cards), 2)
        self.assertEqual(report["inner_shells_skipped"], 0)
