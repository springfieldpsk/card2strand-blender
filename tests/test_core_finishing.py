"""Regression checks for crown flow, volume, tip arcs and plait variation."""
import unittest

import numpy as np
from tests.test_core_regions import ribbons

from card2strand.core.braid import weave
from card2strand.core.crown import comb_dome, frame, front_profile, splice_roots, temple_arc
from card2strand.core.regions import head_layout, trace_regions
from card2strand.core.silhouette import shape_back, tail_shape


class FinishingTests(unittest.TestCase):
    def test_profile_responds_to_raised_front_only(self):
        theta = np.linspace(-.6,.6,120)[:,None]
        phi = np.linspace(-.75,-.4,24)[None,:]
        cap = np.stack(np.broadcast_arrays(np.sin(theta)*np.cos(phi), np.sin(phi),
                                            np.cos(theta)*np.cos(phi)),axis=2)
        query = np.array([-.45,0.,.45])
        def height(h, scale=1.):
            roots = (h*cap+[0.,0.,.3])*scale
            # The estimator reads the first quarter of each synthetic path.
            return front_profile(roots,np.full(3,scale),scale,query,np.full(3,phi[0,5]))
        np.testing.assert_allclose(height(.95),0.)
        self.assertGreater(height(1.075).min(),.05)
        np.testing.assert_allclose(height(1.05),height(1.05,.05),atol=1.e-7)

    def test_soft_transition_preserves_binding_and_topology(self):
        layout = head_layout(ribbons())
        paths = trace_regions(layout,None,count=600,steps=28,seed=42,min_length=.02,weights=None)["positions"]
        cap = comb_dome(layout,count=450,steps=28,seed=59,main=paths,softness=.95,temples=.9)
        ids,_ = splice_roots(cap,paths,layout.radius,.9,11,softness=.95)
        self.assertGreater(len(ids),10)
        self.assertEqual(cap["positions"].shape,(450,28,3))
        tri = cap["support"]
        np.testing.assert_allclose(cap["local"] @ frame(tri)+tri[0],cap["positions"],atol=1.e-8)
        step = np.diff(cap["positions"][ids],axis=1)
        h = np.linalg.norm(step,axis=2)
        tangent = step/h[...,None]
        k = 2*layout.radius*np.linalg.norm(np.diff(tangent,axis=1),axis=2)/(h[:,1:]+h[:,:-1])
        self.assertLess(k.max(),8/.95+1.e-5)

    def test_band_aware_temple_only_changes_sides(self):
        a = np.linspace(-1.55,1.55,81)
        band = np.column_stack([np.sin(a),-.51*np.cos(a),.3+np.cos(a)])
        phi = np.array([[-.44,-.20,.45]])
        rim = temple_arc(phi,np.ones((1,1)),np.ones(3),band,1.)
        self.assertLess(rim[0,0],rim[0,1])
        self.assertEqual(rim[0,2],0.)
        np.testing.assert_array_equal(temple_arc(phi,np.zeros((1,1)),np.ones(3),band,1.),0.)

    def test_gather_preserves_root_and_reinflates_cross_section(self):
        t = np.linspace(0.,1.,28)
        x = np.linspace(-1.,1.,240)[:,None]
        p = np.stack(np.broadcast_arrays(x*(.07+.55*t),.95+1.75*t,.7-3*t),axis=2)
        def run(scale,loft):
            return shape_back(p*scale,np.ones(len(p),bool),scale,gather_strength=.55,
                              gap_strength=1.,seed=2,fullness=loft,curl=.4)[0]
        base,full = run(1.,0.),run(1.,.65)
        self.assertGreater(full[:,15,0].std(),1.1*base[:,15,0].std())
        np.testing.assert_array_equal(full[:,0],p[:,0])
        np.testing.assert_allclose(run(.12,.65),full*.12,atol=1.e-7)

    def test_tip_continues_measured_bend_on_either_side(self):
        t = np.linspace(0.,1.,28)[None,:]
        a = 3*t
        p = np.stack([np.zeros_like(t),1-np.cos(a),-np.sin(a)],axis=2)
        p = np.vstack([p,p*[1,-1,1]])
        delta = tail_shape(p,p,np.zeros((28,3)),t,np.zeros((2,1)),0.,.65)
        np.testing.assert_array_equal(delta[:,:10],0.)
        np.testing.assert_allclose(delta[0],delta[1]*[1,-1,1])
        self.assertGreater(np.linalg.norm(delta[:,-1]),.03)

    def test_weave_preserves_order_and_uses_seed(self):
        path = np.array([[0.,-.12,.18],[0.,-.12,-.22]])
        def run(strength,seed=4):
            result = weave([path],width=.02,pitch=.053,per_path=450,seed=seed,
                           head_radius=.10,variation=strength)
            return result["positions"]
        base,p = run(0.),run(.8)
        np.testing.assert_array_equal(p,run(.8))
        self.assertGreater(np.abs(p-run(.8,7)).max(),.001)
        self.assertEqual(p.shape,base.shape)
        def crosses(points):
            a,b,c = [points[i::3].mean(0) for i in range(3)]
            result = []
            for other in (b,c):
                d = a-other
                ix = np.flatnonzero(np.diff(np.sign(d[:,0])))
                result.extend(zip(ix,np.sign(d[ix,1])))
            return np.array(sorted(result))
        straight, varied = crosses(base),crosses(p)
        self.assertLessEqual(abs(len(straight)-len(varied)),1)
        self.assertTrue((np.diff(varied[:,1])!=0).all())
        self.assertGreater(np.diff(varied[:,0]).std(), np.diff(straight[:,0]).std())
