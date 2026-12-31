"""Synthetic cap islands and deforming hair cards for v2.6 anchors."""
import unittest

import numpy as np

from card2strand.core.braid import bind_braid_spines, weave
from card2strand.core.crown import _supports
from card2strand.core.geometry import CardMesh
from card2strand.core.guides import resample
from card2strand.core.regions import Layout


TARGETS = np.array([[-.68, -.23, .99], [.68, -.23, .99], [0., .66, 1.02]])


def island(points, number, radius=1.):
    faces = [[0, 1, 2]] if len(points) == 3 else [[0, 1, 3], [1, 2, 3], [2, 0, 3]]
    return CardMesh("cap", np.asarray(points)*radius, np.array(faces),
                    island_id=number, source_indices=10*number + np.arange(len(points)))


class CrownAnchorTests(unittest.TestCase):
    def test_prefers_largest_cap_then_lowest_id_over_closer_vertices(self):
        for radius in (.08, 1., 4.):
            with self.subTest(radius=radius):
                cap = np.vstack([TARGETS + [0., 0., .09], [0., 0., 1.3]])
                preferred = island(cap, 4, radius)
                other = island(cap + [0., 0., -.04], 7, radius)
                # A smaller island has an exact match at the left temple.
                small = island(TARGETS + [[0., 0., 0.], [0., 0., .2], [0., 0., .2]], 1, radius)
                layout = Layout(radius, True, [], [small, other, preferred], {}, {}, set())
                ids, tri = _supports(layout)
                np.testing.assert_array_equal(ids, preferred.source_indices[:3])
                np.testing.assert_array_equal(tri, preferred.vertices[:3])

    def test_empty_or_fragmented_cap_uses_pooled_supports(self):
        main = island(TARGETS, 1)
        layout = Layout(1., True, [main], [], {}, {}, set())
        np.testing.assert_array_equal(_supports(layout)[0], main.source_indices)
        # Preserve the pooled cap bonus even with slightly closer main vertices.
        patch = np.array([[0., 0., .1], [.01, 0., .11], [0., .01, .11]])
        layout.cap = [island(target + patch, i+2) for i, target in enumerate(TARGETS)]
        ids, tri = _supports(layout)
        np.testing.assert_array_equal(ids, [20, 30, 40])
        np.testing.assert_allclose(tri, TARGETS + [0., 0., .1])

    def test_rejects_distant_or_flat_supports_before_pooling(self):
        distant = TARGETS.copy()
        distant[1, 0] = -.2  # A wide triangle, but .88 radii from the right target.
        flat = TARGETS.copy()
        flat[2] = [0., -.14, .99]  # Within reach, but double area is only .1224.
        for points, expected in ((distant, [20, 11, 22]), (flat, [20, 21, 12])):
            with self.subTest(expected=expected):
                layout = Layout(1., True, [island(TARGETS, 1)], [island(points, 2)], {}, {}, set())
                np.testing.assert_array_equal(_supports(layout)[0], expected)


def follow(vertices, binding):
    """Evaluate the two Surface Follow Mix nodes on an arbitrary pose."""
    a, b, c = (vertices[binding[key]] for key in ("edge_a", "edge_b", "face_c"))
    edge = a + binding["edge_t"][..., None]*(b-a)
    return edge + binding["face_t"][..., None]*(c-edge)


class BraidAnchorTests(unittest.TestCase):
    def test_spines_are_opt_in_and_do_not_change_weave(self):
        paths = [np.array([[0., -.1, .1], [.01, -.1, .02], [.01, -.1, -.21]]),
                 np.array([[.2, -.1, .1], [.2, -.1, -.12]])]
        options = dict(width=.02, pitch=.06, per_path=7, seed=51, head_radius=.1,
                       variation=.8, end_stagger=.7)
        legacy = weave(paths, **options)
        off = weave(paths, **options, return_spines=False)
        on = weave(paths, **options, return_spines=True)
        keys = ("positions", "tone", "width", "bundle_id", "cycles")
        self.assertEqual(tuple(legacy), keys)
        self.assertEqual(tuple(off), keys)
        self.assertEqual(set(on), set(keys) | {"spines", "path_id"})
        for key in keys:
            for result in (off, on):
                self.assertEqual(result[key].dtype, legacy[key].dtype)
                self.assertEqual(result[key].shape, legacy[key].shape)
                self.assertEqual(result[key].tobytes(), legacy[key].tobytes(), key)
        steps = on["positions"].shape[1]
        self.assertEqual(on["spines"].dtype, np.float64)
        self.assertEqual(on["path_id"].dtype, np.int32)
        np.testing.assert_array_equal(on["spines"], [resample(p, steps) for p in paths])
        np.testing.assert_array_equal(on["path_id"], [0]*7 + [1]*7)

    def test_two_mix_reconstruction_and_evaluated_vertex_ids(self):
        vertices = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
        faces = np.array([[0, 1, 2]], dtype=np.int32)
        ids = np.array([12, 9, 16])
        cards = [CardMesh("mapped", vertices, faces, source_indices=ids),
                 CardMesh("local", vertices + [0., 0., 2.], faces)]
        evaluated = np.zeros((17, 3))
        evaluated[ids] = vertices
        evaluated[3:6] = cards[1].vertices
        # Interior, outside the hypotenuse, and directly above vertex C.
        path = np.array([[.2, .3, .1], [.8, .8, .1], [0., 1., .1]])
        spines = np.stack([path, path + [0., 0., 2.]])
        binding = bind_braid_spines(spines, cards)
        for i, key in enumerate(("edge_a", "edge_b", "face_c")):
            self.assertEqual(binding[key].dtype, np.int32)
            np.testing.assert_array_equal(binding[key], [[ids[i]]*3, [3+i]*3])
        for key in ("edge_t", "face_t"):
            weights = binding[key]
            self.assertEqual(weights.shape, (2, 3))
            self.assertEqual(weights.dtype, np.float32)
            self.assertTrue(((weights >= 0.) & (weights <= 1.)).all())
        np.testing.assert_array_equal(binding["edge_t"][:, -1], 0.)
        expected = spines - [0., 0., .1]
        expected[:, 1, :2] = .5
        self.assertEqual(binding["spine_base"].dtype, np.float64)
        np.testing.assert_allclose(binding["spine_base"], expected, atol=1.e-12)
        np.testing.assert_allclose(follow(evaluated, binding), expected, atol=1.e-6)

    def test_fine_triangles_retain_interior_and_edge_weights(self):
        scale = .00005
        vertices = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])*scale
        card = CardMesh("fine", vertices, np.array([[0, 1, 2]]))
        path = np.array([[[.3, .25, .1], [0., 1., .2], [.5, -.2, .1]]])
        binding = bind_braid_spines(path*scale, [card])
        expected = np.array([[[.3, .25, 0.], [0., 1., 0.], [.5, 0., 0.]]])
        np.testing.assert_allclose(binding["spine_base"]/scale, expected, atol=1.e-6)
        np.testing.assert_allclose(follow(vertices, binding)/scale, expected, atol=1.e-6)

    def test_bent_strip_moves_all_plies_together(self):
        rows = np.linspace(0., 1., 17)
        vertices = np.array([[x, 0., -t] for t in rows for x in (-.1, .1)])
        faces = np.array([face for i in range(0, len(vertices)-2, 2)
                          for face in ((i, i+1, i+2), (i+2, i+1, i+3))])
        card = CardMesh("strip", vertices, faces)
        guide = np.array([[0., .03, 0.], [0., .03, -1.]])
        woven = weave([guide], width=.08, pitch=.25, per_path=30, seed=7,
                      head_radius=1., return_spines=True)
        binding = bind_braid_spines(woven["spines"], [card])
        bent = vertices.copy()
        bent[:, 1] = .3*bent[:, 2]**2
        base = follow(bent, binding)
        t = np.linspace(0., 1., base.shape[1])
        expected = np.column_stack([np.zeros_like(t), np.interp(t, rows, .3*rows**2), -t])
        np.testing.assert_allclose(base[0], expected, atol=1.e-6)

        # Apply the same bound motion to every fibre, including at crossings.
        path_id = woven["path_id"]
        rest = woven["positions"]
        offsets = rest - binding["spine_base"][path_id]
        posed = base[path_id] + offsets

        def ply_centers(points):
            return np.stack([points[woven["bundle_id"] == i].mean(0) for i in range(3)])

        before, after = ply_centers(rest), ply_centers(posed)
        np.testing.assert_allclose(after - after[:1], before - before[:1], atol=1.e-10)
        np.testing.assert_allclose(after[:, -1, 1] - before[:, -1, 1], .3, atol=1.e-6)

    def test_no_source_triangles(self):
        with self.assertRaises(ValueError):
            bind_braid_spines(np.zeros((1, 2, 3)), [])
