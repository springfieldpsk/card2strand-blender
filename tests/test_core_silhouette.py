"""Synthetic ties, loose sections and braid guides. No external assets."""
from dataclasses import replace
import unittest

import numpy as np
from tests.test_core_regions import ribbons

from card2strand.core.braid import braid_paths, weave
from card2strand.core.crown import comb_dome, frame, splice_roots
from card2strand.core.regions import head_layout, trace_regions
from card2strand.core.silhouette import shape_back


class SilhouetteTests(unittest.TestCase):
    def test_ties_are_separate_and_roots_locked(self):
        rng = np.random.default_rng(4)
        t = np.linspace(0,1,28)
        p = np.empty((480,28,3))
        p[..., 0] = np.repeat([-1.,1.],240)[:,None] + rng.normal(size=(480,1))*(.015+.2*t)
        p[..., 1] = .65 + 1.2*t
        p[..., 2] = .76 - 3*t
        def run(scale):
            return shape_back(p*scale, np.ones(len(p),bool), scale,
                              gather_strength=.65, gap_strength=.85, seed=4)
        result, tail = run(1.)
        self.assertEqual(len(tail),len(p))
        np.testing.assert_array_equal(result[:,0],p[:,0])
        self.assertLess(result[:240,18,0].std(),p[:240,18,0].std())
        self.assertGreater(result[240:,18,0].mean(),.85)
        np.testing.assert_allclose(run(.35)[0],result*.35,atol=1.e-10)

    def test_rear_gap_closes_without_changing_length_budget(self):
        p = np.zeros((1500,28,3))
        x = np.linspace(-.96,.96,len(p))
        p[...,0] = (x+.04*np.sign(x))[:,None]
        p[...,1] = 1.
        p[...,2] = np.linspace(1,-2.5,28)
        mask = np.ones(len(p),bool)
        q, ids = shape_back(p,mask,1.,gather_strength=.5,gap_strength=.90,seed=43)
        self.assertEqual(len(ids),0)
        self.assertEqual(q.shape,p.shape)
        np.testing.assert_array_equal(p[:,0],q[:,0])
        def gap(x):
            return np.diff(np.sort(x[abs(x)<.5])).max()
        self.assertLess(gap(q[:,9,0]),gap(p[:,9,0])*.25)
        np.testing.assert_array_equal(q[...,1:],p[...,1:])

    def test_a_distinct_band_is_required(self):
        layout = head_layout(ribbons())
        self.assertFalse(braid_paths(layout,"AUTO",None,.019,0.))
        a = np.linspace(-1.55,1.55,90)
        arch = np.column_stack([np.sin(a),-.3*np.cos(a),.3+np.cos(a)])*layout.radius
        layout.cap.append(replace(layout.main[0],vertices=arch,source_indices=np.arange(len(a))))
        guide, = braid_paths(layout,"AUTO",None,.019,0.)
        self.assertTrue(guide[0,0]<0<guide[-1,0])
        self.assertGreater(guide[:,2].max(),.1)
        self.assertFalse(braid_paths(layout,"OFF",None,.019,0.))
        with self.assertRaises(ValueError):
            braid_paths(layout,"CURVE",[],.019,0.)

    def test_plaits_are_independent_and_alternate(self):
        path = np.array([[0.,-.08,.10],[0.,-.08,-.20]])
        data = weave([path,path+[.2,0.,0.]],width=.025,pitch=.063,
                     per_path=90,seed=9,head_radius=.1)
        groups = data["bundle_id"]
        np.testing.assert_array_equal(np.bincount(groups),[30]*6)
        p = data["positions"]
        self.assertTrue(np.isfinite(p).all())
        self.assertTrue((data["width"]>0.).all())
        # Both braids make repeated over/under passes.
        for group in (0,3):
            normal = np.array([0. if group==0 else .2,-.08,0.])
            across = np.cross([0.,0.,-1.], normal)
            crossings = []
            for other in (group+1, group+2):
                diff = p[groups==group].mean(0)-p[groups==other].mean(0)
                ix = np.flatnonzero(np.diff(np.sign(diff@across)))
                crossings.extend(zip(ix, np.sign(diff[ix]@normal)))
            self.assertGreater(len(crossings),12)
            # A strand goes over one neighbour, then under the other.
            self.assertTrue((np.diff([v for _,v in sorted(crossings)])!=0).all())

    def test_bridge_count_coordinates_and_blocking(self):
        layout = head_layout(ribbons())
        trace = trace_regions(layout,None,count=250,steps=28,seed=1,min_length=.02,weights=None)
        def dome():
            return comb_dome(layout,count=128,steps=28,seed=7)
        cap = dome()
        ids, _ = splice_roots(cap, trace["positions"],layout.radius,1.,2)
        self.assertGreater(len(ids),20)
        self.assertEqual(len(cap["positions"]),128)
        tri = cap["support"]
        np.testing.assert_allclose(cap["local"] @ frame(tri)+tri[0],cap["positions"],atol=1e-8)
        cap = dome()
        ids, _ = splice_roots(cap, trace["positions"],layout.radius,1.,2,
                              lambda p:np.ones(len(p),bool))
        self.assertEqual(len(ids),0)
        np.testing.assert_array_equal(cap["positions"],dome()["positions"])
