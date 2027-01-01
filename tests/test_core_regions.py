"""Generated ribbons exercise filtering, proportional density and the crown frame."""
from dataclasses import replace
import unittest

import numpy as np

from card2strand.core.crown import comb_dome, frame
from card2strand.core.geometry import CardMesh
from card2strand.core.regions import accent_masks, allocate, head_layout, trace_regions


def ribbons():
    """A synthetic circular cut. No character meshes or image files needed."""
    cards = []
    for i, angle in enumerate(np.arange(12)*np.pi/6):
        vertices, uvs, faces = [], [], []
        for j in range(10):
            t = j / 9
            for side in (-1, 1):
                theta = angle + side*.20
                rho = .034 + .067*np.sin(np.minimum(t*2.6, np.pi/2))
                bottom = -.022 if i in (0, 1, 11) else -.14
                vertices.append([np.sin(theta)*rho, -np.cos(theta)*rho, .133*(1-t) + bottom*t])
                uvs.append([(.5+.45*side+i)/12, t])
            if j:
                v = 2*j
                faces.extend([(v-2,v,v-1), (v-1,v,v+1)])
        cards.append(CardMesh(f"strip-{i}", np.array(vertices), np.array(faces), np.array(uvs),
                              island_id=i, source_indices=np.arange(20)+20*i, length_m=.25))
    return cards


class RegionTests(unittest.TestCase):
    def test_scale_invariant_filter_and_partial_input(self):
        cards = ribbons()
        low = replace(cards[0], vertices=cards[0].vertices - [0,0,.21], island_id=12)
        flipped = replace(cards[0], out_dot=-.8, island_id=13)
        fragment = replace(cards[0], length_m=.018, island_id=14)
        for size in (.24, 1., 5.6):
            scaled = [replace(c, vertices=c.vertices*size, length_m=c.length_m*size)
                      for c in [*cards, low, flipped, fragment]]
            layout = head_layout(scaled)
            self.assertTrue(layout.full_head)
            self.assertEqual(layout.excluded, {12:'low', 13:'inward', 14:'fragment'})
            self.assertEqual(len(head_layout(scaled, smart=False).main), 15)
        isolated = head_layout([flipped])
        self.assertFalse(isolated.full_head)
        self.assertEqual(len(isolated.main), 1)

    def test_apportionment(self):
        np.testing.assert_array_equal(allocate(13, [1,1,1,5], [1,1,1,0]), [5,4,4,0])
        np.testing.assert_array_equal(allocate(53, [3,1,0], [1,0,1]), [53,0,0])
        with self.assertRaises(ValueError):
            allocate(100,[0,0],[1,1])

    def test_long_nape_fill_has_a_ceiling(self):
        strips = ribbons()
        base = strips[6]
        low = replace(base, island_id=50, vertices=base.vertices - [0,-.05,.165],
                      source_indices=base.source_indices + 500)
        layout = head_layout([*strips, low])
        self.assertEqual(layout.underlay, {50})
        result = trace_regions(layout, None, count=1000, steps=16, min_length=.02,
                               weights=[1,0,0,0], seed=3)
        self.assertEqual(len(result["card_ids"]), 1000)
        self.assertEqual(np.count_nonzero(result["card_ids"] == 50), 240)

    def test_color_outliers_ignore_brightness(self):
        cards = ribbons()
        tex = np.broadcast_to(np.linspace(.12,.75,256)[None,:,None], (20,256,3)).copy()
        self.assertFalse(accent_masks(cards, tex, .13))
        tex[:,:21] = (.65,.06,.25)
        self.assertEqual(list(accent_masks(cards, tex, .13)), [0])
        layout = head_layout(cards)
        options = dict(count=500, steps=12, min_length=.015, seed=57, weights=[4,2,3,1])
        a = trace_regions(layout, tex, **options)
        b = trace_regions(layout, tex, **options)
        np.testing.assert_array_equal(a['positions'], b['positions'])
        np.testing.assert_array_equal(np.bincount(a['regions']), [200,100,150,50])
        self.assertTrue((a['card_ids'][a['regions']==3] == 0).all())
        plain = trace_regions(layout, None, **options)
        self.assertEqual(len(plain['positions']), 500)
        self.assertFalse((plain['regions']==3).any())

    def test_combed_dome_is_continuous_and_rigid_equivariant(self):
        layout = head_layout(ribbons())
        a = comb_dome(layout, count=2048, steps=28, seed=42)
        p = a["positions"]
        self.assertTrue((a["width"] > 0).all() and (a["tone"] > 0).all())
        d = np.diff(p, axis=1)
        self.assertGreater(np.linalg.norm(d,axis=2).min(), .0001)
        self.assertTrue(((d[:,1:] * d[:,:-1]).sum(2) > 0.).all())
        self.assertGreater(np.ptp(p[...,0]), .13)
        self.assertGreater(np.ptp(p[...,1]), .12)
        rot = np.array([[0.,1.,0.], [0.,0.,1.], [1.,0.,0.]])
        shift = np.array([-.19, .5, .98])
        tri = a["support"] @ rot + shift
        actual = a["local"] @ frame(tri) + tri[0]
        np.testing.assert_allclose(actual, p @ rot + shift, atol=1e-8)
        b = comb_dome(layout, count=2048, steps=28, seed=42, parting=.25)
        self.assertGreater(np.abs(p-b["positions"]).max(), .005)
        with self.assertRaises(ValueError):
            frame(np.zeros((3,3)))
