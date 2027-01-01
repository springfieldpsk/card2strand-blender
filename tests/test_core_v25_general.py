"""Synthetic regressions for dye, material, scale and atlas handling."""
from dataclasses import replace
from types import SimpleNamespace
import unittest

import numpy as np

from card2strand.core.color_sampling import (
    bilinear_sample_image,
    find_material_diffuse_images,
    sample_card_textures,
)
from card2strand.core.fringe_layers import FringeLayers, layer_fringe
from card2strand.core.geometry import CardMesh
from card2strand.core.isoline import trace_isolines
from card2strand.core.pigment import calibrate
from card2strand.core.regions import BACK, FRONT, SIDE, accent_masks
from card2strand.core.strand_volume import StrandVolume, volume_offsets


def ribbon(lo=0., hi=1., island=0, slot=0):
    return CardMesh(
        "ribbon", np.array([[-.02, 0., .1], [.02, 0., .1],
                            [-.02, -.01, -.1], [.02, -.01, -.1]]),
        np.array([[0, 2, 1], [1, 2, 3]]),
        np.array([[lo, 1.], [hi, 1.], [lo, 0.], [hi, 0.]]),
        island_id=island, material_index=slot,
    )


class PigmentTests(unittest.TestCase):
    def test_brightness_gate_on_neutral_ramp(self):
        for value, gain in ((.008, 1.), (.02, 1.), (.06, 1.), (.13, 1.26),
                            (.20, 1.52), (.30, 1.52)):
            with self.subTest(value=value):
                rgb, pigment = calibrate([value] * 3)
                self.assertEqual(pigment, 0.)
                np.testing.assert_allclose(rgb, value * gain, rtol=2.e-7)
        self.assertLessEqual(calibrate([.02] * 3)[0].mean(), .035)

    def test_dye_order_strength_and_desaturation(self):
        colors = np.array([[.02] * 3, [.05, .03, .02], [.30] * 3, [.48, .39, .26],
                           [.65, .03, .02], [.02, .03, .65]], np.float32)
        np.testing.assert_array_equal(calibrate(colors, strength=0.)[0], colors)
        for color in colors:
            with self.subTest(color=color):
                rgb, pigment = calibrate(color)
                self.assertTrue(np.isfinite(rgb).all())
                self.assertEqual(np.argmax(rgb), np.argmax(color))
                self.assertEqual(np.ptp(calibrate(color, saturation=0.)[0]), 0.)
                if color.max() < .06:
                    self.assertLessEqual(rgb.mean(), .035)
                if color.max() > .6:
                    self.assertEqual(pigment, 1.)
                    self.assertGreater(np.ptp(rgb), np.ptp(color))
        blonde, pigment = calibrate(colors[3])
        self.assertTrue(0. < pigment < 1.)
        self.assertTrue(blonde[0] > blonde[1] > blonde[2])
        np.testing.assert_allclose(blonde, [.58598274, .49140090, .28616910], rtol=2.e-7)

    def test_panel_boost_targets_brightest_median_and_caps_at_1_55(self):
        rgb = np.repeat(np.array([.60, .40, .20])[:, None, None], 3, axis=2)
        regions = np.array([BACK, FRONT, SIDE])
        result, _ = calibrate(rgb, regions=regions)
        # The middle panel matches the brightest, the dimmest hits the cap.
        np.testing.assert_allclose(result[:, 0, 0], np.array([.60, .60, .20*1.55])*1.52)
        np.testing.assert_array_equal(calibrate(rgb, strength=0., regions=regions)[0],
                                      rgb.astype(np.float32))


class MaterialTests(unittest.TestCase):
    def test_diffuse_discovery_is_scoped_to_each_slot(self):
        def node(name):
            return SimpleNamespace(type="TEX_IMAGE", image=SimpleNamespace(name=name))

        def material(*nodes):
            return SimpleNamespace(use_nodes=True, node_tree=SimpleNamespace(nodes=nodes))

        linked, named, other = node("linked"), node("Albedo"), node("other")
        entry = SimpleNamespace(is_linked=True, links=[SimpleNamespace(from_node=linked)])
        shader = SimpleNamespace(type="BSDF_PRINCIPLED", inputs={"Base Color": entry})
        slots = [material(named, shader, linked), None, material(other, named),
                 material(), material(other), SimpleNamespace(use_nodes=False)]
        mesh = SimpleNamespace(data=SimpleNamespace(materials=slots))
        self.assertEqual(find_material_diffuse_images(mesh),
                         {0: linked.image, 2: named.image, 4: other.image})
        self.assertEqual(find_material_diffuse_images(None), {})

    def test_sampling_preserves_curve_order_shape_and_origin(self):
        image = np.arange(18, dtype=np.float32).reshape(3, 2, 3) / 18
        images = {3: 1. - image, 0: image, -1: image * .5}
        ids = np.array([91, 34, 91, 8, 13])
        mapping = {91: 3, 34: 0, 8: 7}
        coords = np.random.default_rng(73).random((len(ids), 4, 2))
        for uv in (coords, coords[:, 0]):
            for origin in (True, False):
                kw = dict(origin_bottom_left=origin)
                actual = sample_card_textures(images, ids, mapping, uv, **kw)
                expected = np.stack([bilinear_sample_image(images[slot], row, **kw)
                                     for slot, row in zip((3, 0, 3, -1, 0), uv)])
                self.assertEqual(actual.dtype, np.float32)
                np.testing.assert_array_equal(actual, expected)
                np.testing.assert_array_equal(sample_card_textures(image, ids, mapping, uv, **kw),
                                              bilinear_sample_image(image, uv, **kw))
        del images[-1]
        actual = sample_card_textures(images, ids, mapping, coords)
        np.testing.assert_array_equal(actual[3], bilinear_sample_image(images[3], coords[3]))
        with self.assertRaises(ValueError):
            sample_card_textures({}, ids, mapping, coords)

    def test_accent_masks_use_correct_image_with_overlapping_uvs(self):
        cards = [ribbon(island=i, slot=slot) for i, slot in enumerate((3, 9, 0, 3, 3))]
        neutral = np.full((2, 2, 3), .4, np.float32)
        accent = np.full_like(neutral, [.8, .04, .10])
        for texture in (None, {}, neutral, {3: neutral}):
            self.assertEqual(accent_masks(cards, texture, .13), {})
        for textures in ({3: neutral, 9: accent}, {9: accent, -1: neutral}):
            masks = accent_masks(cards, textures, .13)
            self.assertEqual(list(masks), [1])
            np.testing.assert_array_equal(masks[1], [True, True])


class ScaleTests(unittest.TestCase):
    def setUp(self):
        t = np.linspace(0., 1., 21)[None, :] ** 1.2
        x = np.random.default_rng(97).uniform(-.07, .07, (160, 1))
        self.points = np.stack((x + .009*np.sin(4*t), .035 + .2*x + .04*t,
                                .13 - (.24 + .4*x)*t), axis=-1)

    def test_volume_scales_with_clumping_undercoat_and_shift_bound(self):
        spec = StrandVolume(bundle_size=12, undercoat=.8, max_shift_mm=4.)
        layers = np.arange(len(self.points)) % 4 - 1
        expected = volume_offsets(self.points, spec, layers=layers)
        self.assertAlmostEqual(np.linalg.norm(expected.offset, axis=2).max(), .004)
        for k in (.1, 1., 10.):
            scaled = replace(spec, head_radius=.105*k, max_shift_mm=spec.max_shift_mm*k)
            actual = volume_offsets(self.points*k, scaled, layers=layers)
            np.testing.assert_allclose(actual.offset/k, expected.offset, rtol=0., atol=1.e-14)
            for name in ("tone", "width"):
                np.testing.assert_allclose(getattr(actual, name), getattr(expected, name),
                                           rtol=0., atol=2.e-15)
            np.testing.assert_array_equal(actual.bundle_id, expected.bundle_id)
            np.testing.assert_array_equal(actual.wisps, expected.wisps)

    def test_fringe_scales_with_local_frame_and_tip_bounds(self):
        points = self.points.copy()
        points[..., 1] *= -1
        spec = FringeLayers((-.06, -.13, -.16), (.05, -.02, -.04), max_shift=.0015)
        expected = layer_fringe(points, spec)
        self.assertEqual(set(expected[-1]), {-1, 0, 1, 2})
        self.assertGreater(np.abs(expected[0]).max(), .001)
        for k in (.1, 1., 10.):
            scaled = replace(spec, tip_min=tuple(np.array(spec.tip_min)*k),
                             tip_max=tuple(np.array(spec.tip_max)*k), pitch=spec.pitch*k,
                             height=spec.height*k, sweep=spec.sweep*k, stagger=spec.stagger*k,
                             max_shift=spec.max_shift*k, head_radius=.105*k)
            actual = layer_fringe(points*k, scaled)
            np.testing.assert_allclose(actual[0]/k, expected[0], rtol=0., atol=1.e-14)
            for a, b in zip(actual[1:3], expected[1:3]):
                np.testing.assert_allclose(a, b, rtol=0., atol=1.e-12)
            np.testing.assert_array_equal(actual[3], expected[3])
            np.testing.assert_array_equal(actual[4], expected[4])

    def test_invalid_head_radius(self):
        for spec in (StrandVolume(), FringeLayers((-1.,)*3, (1.,)*3)):
            for radius in (0., -.1, np.nan, np.inf):
                with self.assertRaises(ValueError):
                    replace(spec, head_radius=radius)


class PackedStripTests(unittest.TestCase):
    def test_narrow_cards_have_independent_peak_grids(self):
        bounds = [(.10, .12), (.61, .63)]
        cards = [ribbon(lo, hi, i) for i, (lo, hi) in enumerate(bounds)]
        result = trace_isolines(cards, np.zeros(3), count=8192, steps=8, seed=14,
                                min_length=.01, axis="U")
        for i, (lo, hi) in enumerate(bounds):
            u = result["strand_uvs"][result["card_ids"] == i, 0, 0]
            self.assertTrue(np.all((u > lo) & (u < hi)))
            # Four intervals give three distinct interior peaks on each strip.
            phase = 4. * (u - lo) / (hi - lo)
            centers = np.arange(1, 4)[:, None]
            peaks = (np.abs(phase - centers) < .18).sum(1)
            valleys = (np.abs(phase - centers - .5) < .18).sum(1)
            self.assertTrue(np.all(peaks > 2 * valleys))
            self.assertGreater(valleys.min(), 0)

        # Replay the v2.4 global sampler on a ribbon with two equal-area faces.
        for span in (.0625, .125, .25, 1.):
            with self.subTest(span=span):
                result = trace_isolines([ribbon(0., span)], np.zeros(3), count=128,
                                        steps=8, seed=14, min_length=.01, axis="U")
                rng = np.random.default_rng(14)
                rng.choice(2, 128, p=[.5, .5])
                raw = rng.uniform(0., span, 128)
                peak = np.rint(raw * 16.) / 16.
                h = np.where(rng.random(128) < .64, peak + rng.normal(0., .14 / 16., 128), raw)
                h = np.where((h <= 0.) | (h >= span), raw, h)
                expected = np.clip(h, 1.e-6, span - 1.e-6).astype(np.float32)
                self.assertEqual(result["strand_uvs"][:, 0, 0].tobytes(), expected.tobytes())


if __name__ == "__main__":
    unittest.main()
