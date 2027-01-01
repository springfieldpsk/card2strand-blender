"""Regression tests for the live secondary lock generator. No Blender process required."""

from __future__ import annotations

from dataclasses import replace
import unittest

import numpy as np

from card2strand.core.strand_volume import StrandVolume, project_volume, volume_offsets


class SecondaryLockTests(unittest.TestCase):
    def setUp(self):
        self.q = np.zeros((360, 28, 3))
        self.q[:, :, 0] = np.linspace(-0.047, 0.047, len(self.q))[:, None]
        self.q[:, :, 1] = -0.095
        self.q[:, :, 2] = 0.105 - 0.18 * np.linspace(0.0, 1.0, 28) ** 1.35
        self.ids = np.arange(len(self.q)) * 5 + 12
        self.layers = np.arange(len(self.q)) % 4 - 1
        self.config = StrandVolume(bundle_size=30, seed=105, max_shift_mm=9.0)

    def test_planar_fan_gains_depth_flow_and_split_ends(self):
        result = volume_offsets(self.q, self.config)
        p = self.q + result.offset
        labels = result.bundle_id
        self.assertEqual(len(np.unique(labels)), 12)
        self.assertLessEqual(np.ptp(np.bincount(labels)), 1)
        depth = [np.std(p[labels == n, 16, 1]) for n in np.unique(labels)]
        self.assertGreater(np.median(depth), 0.00032)
        self.assertGreater(np.std(p[:, -1, 2]), 0.002)
        self.assertGreater(np.std(p[:, 18, 0] - p[:, 15, 0]), 0.0004)
        self.assertGreater(result.wisps.sum(), 0)
        self.assertLess(result.wisps.sum(), len(self.q) * 0.1)
        self.assertTrue((result.width > 0.0).all() and (result.tone > 0.0).all())
        self.assertGreater(np.std(result.tone[:, 15]), 0.04)

    def test_locks_follow_ids_and_preserve_the_fringe_partition(self):
        order = np.random.default_rng(660).permutation(len(self.q))
        a = volume_offsets(self.q, self.config, curve_ids=self.ids, layers=self.layers)
        b = volume_offsets(self.q[order], self.config, curve_ids=self.ids[order], layers=self.layers[order])
        for first, second in zip(a, b):
            np.testing.assert_array_equal(first[order], second)
        for group in np.unique(a.bundle_id):
            layer = self.layers[a.bundle_id == group]
            self.assertTrue((layer >= 0).all() or (layer < 0).all())
        other = volume_offsets(self.q, replace(self.config, seed=106), curve_ids=self.ids, layers=self.layers)
        np.testing.assert_array_equal(a.bundle_id, other.bundle_id)
        self.assertFalse(np.array_equal(a.offset, other.offset))

    def test_pins_are_exact_and_uneven_chords_cannot_fold(self):
        keep = np.zeros(self.q.shape[:2])
        keep[:6] = 1.0
        keep[20:50, 12:19] = 1.0
        original = self.q.copy()
        result = volume_offsets(self.q, self.config, protection=keep)
        np.testing.assert_array_equal(self.q, original)
        keep[:, :3] = 1.0
        np.testing.assert_array_equal(result.offset[keep == 1], 0.0)
        np.testing.assert_array_equal(result.width[keep == 1], 1.0)
        np.testing.assert_array_equal(result.tone[keep == 1], 1.0)
        self.assertLessEqual(np.linalg.norm(result.offset, axis=2).max(), 0.00900001)
        v = np.diff(self.q, axis=1)
        d = np.diff(result.offset, axis=1)
        self.assertLessEqual((np.linalg.norm(d, axis=2) / np.linalg.norm(v, axis=2)).max(), 0.620001)
        self.assertTrue((np.sum(v * (v + d), axis=2) > 0.0).all())

    def test_axis_parallel_single_strand_and_repeated_guides_are_finite(self):
        q = self.q[:1].copy()
        q[:, :, :2] = 0.0
        for count in (1, 65):
            result = volume_offsets(np.repeat(q, count, axis=0), self.config)
            self.assertTrue(np.isfinite(result.offset).all())
            self.assertGreater(np.linalg.norm(result.offset[:, :, 0:2]), 0.0)

    def test_projection_matches_live_nonorthogonal_axes(self):
        delta = volume_offsets(self.q[:12], self.config).offset

        def axis(v):
            return np.broadcast_to(np.array(v), delta.shape)

        normal = axis([0.0, 0.8, 0.6])
        side = axis([1.0, 0.0, 0.0])
        tangent = axis([0.0, 0.0, 1.0])
        weights = project_volume(delta, normal, side, tangent, maximum=0.08)
        actual = normal * weights[:, :, :1] + side * weights[:, :, 1:2] + tangent * weights[:, :, 2:]
        np.testing.assert_allclose(actual, delta, atol=1.0e-12)
        small = project_volume(delta, normal, side, tangent, maximum=0.002)
        worst = np.hypot(abs(small[:, :, 0]) + abs(small[:, :, 2]), small[:, :, 1])
        self.assertLessEqual(worst.max(), 0.002000001)
        # A single scale along each strand preserves its shape near tight turns.
        np.testing.assert_allclose(small * weights[:, -1:, 2:], weights * small[:, -1:, 2:], atol=1.0e-14)
        bad = project_volume(delta, tangent, side, tangent, maximum=0.08)
        np.testing.assert_array_equal(bad, 0.0)

    def test_reject_invalid_inputs(self):
        for kw in (
            {"seed": -1},
            {"bundle_size": 1},
            {"contrast": float("nan")},
            {"wisp_fraction": 0.4},
            {"undercoat": 2},
            {"max_shift_mm": float("inf")},
        ):
            with self.assertRaises(ValueError):
                replace(self.config, **kw)
        for options in (
            {"layers": self.layers[:-1]},
            {"curve_ids": self.ids * 0},
            {"protection": self.q},
            {"protection": np.full(self.q.shape[:2], np.nan)},
        ):
            with self.assertRaises(ValueError):
                volume_offsets(self.q, self.config, **options)
        for q in (self.q[:0], self.q[:, :4], np.zeros_like(self.q), self.q * np.nan):
            with self.assertRaises(ValueError):
                volume_offsets(q, self.config)
