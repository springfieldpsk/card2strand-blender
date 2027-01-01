"""Eight procedural groom archetypes in a Z-up, head-local frame."""
import unittest

import numpy as np

from card2strand.core.braid import (
    band_card,
    band_cards,
    bind_braid_spines,
    braid_paths,
    ease_crossovers,
    fitted_paths,
    strip_path,
    weave,
)
from card2strand.core.color_sampling import sample_card_textures
from card2strand.core.crown import comb_dome, frame, splice_roots
from card2strand.core.geometry import CardMesh
from card2strand.core.isoline import trace_isolines
from card2strand.core.pigment import calibrate
from card2strand.core.regions import (
    ACCENT,
    BACK,
    FRONT,
    SIDE,
    accent_masks,
    estimate_origin,
    head_layout,
    trace_regions,
)
from card2strand.core.silhouette import fill_gaps, shape_back, tail_groups
from card2strand.core.strand_volume import StrandVolume, volume_offsets

R = .105
T = np.linspace(0., 1., 21)


def xyz(x, y, z):
    return np.stack(np.broadcast_arrays(x, y, z), axis=-1)


class Groom:
    """Build triangulated UV grids in radii with shared evaluated vertex numbering."""

    def __init__(self, scale=1.):
        self.r = R*scale
        self.cards = []
        a = np.linspace(0., 2*np.pi, 25)
        b = np.linspace(.05, 1.5, 9)[:, None]
        self.grid(xyz(np.sin(b)*np.sin(a), -np.sin(b)*np.cos(a), .3+1.06*np.cos(b)))

    def grid(self, p, slot=0, out_dot=1.):
        n, m = p.shape[:2]
        i = np.arange(n*m).reshape(n, m)[:-1, :-1].ravel()
        faces = i[:, None] + [0, m, 1, 1, m, m+1]
        uv = xyz(np.linspace(0., 1., m), np.linspace(0., 1., n)[:, None], 0.)[..., :2]
        start = sum(len(c.vertices) for c in self.cards)
        card = CardMesh("grid", self.r*p.reshape(-1, 3), faces.reshape(-1, 3),
                        uv.reshape(-1, 2), island_id=len(self.cards), material_index=slot,
                        out_dot=out_dot,
                        source_indices=start + np.arange(n*m),
                        length_m=self.r*np.linalg.norm(np.diff(p, axis=0), axis=2).sum(0).mean())
        self.cards.append(card)
        return card

    def lock(self, path, across, slot=0, out_dot=1.):
        return self.grid(np.stack([path-.5*np.asarray(across), path+.5*np.asarray(across)], 1),
                         slot, out_dot)

    def fringe(self):
        for a in np.linspace(-1.55, 1.55, 7):
            rho = .42 + .61*np.sin(T*np.pi/2)
            drop = 2.6 if abs(a) > 1.2 else 1.55
            self.lock(xyz(rho*np.sin(a), -rho*np.cos(a), 1.24-drop*T),
                      .30*np.array([np.cos(a), np.sin(a), 0.]))

    def curtains(self):
        self.fringe()
        for x in (-.735, -.285, .285, .735):
            self.lock(xyz(x, .98+.08*T, .62-3.1*T), [.45, 0., 0.])

    def pony(self, height=.68):
        self.fringe()
        for x in (-1., 0., .86):
            fan = .08 + .37*np.sin(2.6*T)
            self.lock(xyz(x*fan, 1.+1.04*np.sin(2.88*T), height-2.85*T),
                      xyz(.19+.30*T, 0., 0.))

    def twin_bands(self):
        return [self.lock(xyz(side, -.48+1.1*T, 1.12-1.35*T),
                          [0., side*.0945, side*.077], slot=slot)
                for slot, side in enumerate((-1., 1.))]

    def trace(self, count=256, textures=None, estimate_radius=False):
        layout = head_layout(self.cards, radius=0. if estimate_radius else self.r)
        paths = trace_regions(layout, textures, count=count, steps=32, seed=17,
                              min_length=.2*layout.radius, weights=[6, 2, 2, 1])
        return layout, paths


def finish(layout, trace):
    r = layout.radius
    points = trace["positions"]
    volume = volume_offsets(points, StrandVolume(head_radius=r, max_shift_mm=200*r, bundle_size=24))
    shaped, tied = shape_back(points+volume.offset, trace["regions"] == BACK, r,
                              gather_strength=.9, gap_strength=.9, seed=13, fullness=.45, curl=.7)
    crown = comb_dome(layout, count=128, steps=points.shape[1], seed=9)
    bridges = splice_roots(crown, shaped, r, 1., 73)
    return volume, shaped, tied, crown, bridges


class ArchetypeTests(unittest.TestCase):
    def assert_no_folds(self, p):
        d = np.diff(p, axis=1)
        self.assertTrue(np.all((d[:, 1:]*d[:, :-1]).sum(2) > 0.))

    def test_long_straight_full_head(self):
        groom = Groom()
        groom.curtains()
        layout, trace = groom.trace(1200)
        self.assertTrue(layout.full_head)
        self.assertEqual(set(trace["regions"]), {BACK, FRONT, SIDE})
        rear = trace["positions"][trace["regions"] == BACK] / layout.radius
        self.assertEqual(len(tail_groups(rear)), 0)
        filled = fill_gaps(rear, .95, np.random.default_rng(21))

        def gap(p):
            x = p[:, 12, 0]
            return np.diff(np.sort(x[abs(x) < .4])).max()

        self.assertLess(gap(filled), .5*gap(rear))
        np.testing.assert_array_equal(filled[:, 0], rear[:, 0])
        _, shaped, tied, crown, bridges = finish(layout, trace)
        self.assertEqual(len(tied), 0)
        self.assertGreater(len(bridges[0]), 20)
        tri = crown["support"]
        np.testing.assert_allclose(crown["local"] @ frame(tri)+tri[0], crown["positions"], atol=1e-8)
        self.assert_no_folds(shaped)
        self.assert_no_folds(crown["positions"])

        # A dense curtain already far outside the skull still has no flare.
        straight = rear.copy()
        straight[..., 0] *= .1
        straight[..., 1] += .60
        self.assertFalse(tail_groups(straight))

        # A flared curtain can project far enough but lack a compact knot.
        fan = np.tile(xyz(.125, 1.125+.85*T, .375-2.*T), (11, 1, 1))
        fan[:4, :, 0] += np.repeat([-.31, .31], 2)[:, None]
        fan[4:8, :, 2] += np.repeat([-.31, .31], 2)[:, None]
        self.assertFalse(tail_groups(fan))

    def test_high_ponytail(self):
        groom = Groom()
        groom.pony()
        # Even long, narrow locks are ambiguous without a mirrored partner.
        groom.lock(xyz(-1., -.45, .7-2.*T), [0., .11, 0.])
        groom.lock(xyz(1., -.75, .7-2.*T), [0., .11, 0.])
        layout, trace = groom.trace(640)
        self.assertFalse(band_cards(layout))
        self.assertFalse(braid_paths(layout, "AUTO", None, .015, 0.))
        rear = trace["positions"][trace["regions"] == BACK]
        group, = tail_groups(rear/layout.radius)
        self.assertEqual(len(group), len(rear))
        volume, shaped, tied, _, _ = finish(layout, trace)
        self.assertEqual(len(tied), len(group))
        before = (trace["positions"]+volume.offset)[tied]
        after = shaped[tied]
        np.testing.assert_array_equal(before[:, 0], after[:, 0])

        def spread(p):
            x = p[:, 16, 0]
            return np.percentile(abs(x-np.median(x)), [25, 95])

        inner, outer = spread(before)
        self.assertLess(spread(after)[0], inner)
        self.assertGreater(spread(after)[1], .8*outer)
        # The tips still turn back toward the head after gathering.
        self.assertGreater(np.median(after[:, 16, 1]-after[:, -1, 1]), .55*layout.radius)

    def test_twins_and_low_nape(self):
        for asymmetric in (False, True):
            groom = Groom()
            groom.fringe()
            for side in (-1, 1):
                dz = .28 if asymmetric and side == 1 else 0.
                groom.lock(xyz(side*(.95+.82*np.sin(2.4*T)), .2+.14*T,
                               .4+dz-1.21*T), xyz(0., .23+.21*T, 0.))
            layout, trace = groom.trace()
            p = trace["positions"][trace["regions"] == BACK] / layout.radius
            groups = tail_groups(p)
            self.assertEqual(len(groups), 2)
            q, tied = shape_back(p, np.ones(len(p), bool), 1., gather_strength=.9,
                                 gap_strength=.8, seed=5)
            self.assertEqual(len(tied), len(p))
            for side in (-1, 1):
                ids = np.flatnonzero(side*p[:, 0, 0] > 0)
                self.assertTrue(any(np.array_equal(ids, g) for g in groups))
                self.assertTrue((side*q[ids, :, 0] > 0).all())
                self.assertLess(q[ids, 18, 1].std(), p[ids, 18, 1].std())
            self.assertFalse(band_cards(layout))

        # Each small, forward-mounted tie supplies only 10% of the hair.
        side = np.repeat([-1., 1.], 20)[:, None]
        tails = xyz(side*(.95+.86*T), -.34, .4-1.33*T)
        loose = np.broadcast_to(xyz(0., 1., .5-2.*T), (160, len(T), 3))
        small = tail_groups(np.vstack([tails, loose]))
        self.assertEqual(sorted(map(len, small)), [20, 20])

        low = Groom()
        low.pony(-.50)
        layout, trace = low.trace()
        p = trace["positions"][trace["regions"] == BACK] / layout.radius
        group, = tail_groups(p)
        np.testing.assert_allclose(p[group, 0, 2], -.5, atol=1.e-6)
        curtain = xyz(np.linspace(-.18, .18, 100)[:, None], 1.+.9*T, -.5-2.*T)
        self.assertFalse(tail_groups(curtain))

    def test_exterior_lower_back_locks(self):
        for with_underlay in (False, True):
            with self.subTest(with_underlay=with_underlay):
                groom = Groom()
                groom.fringe()
                outer = groom.lock(xyz(.4, .74+.27*T, -.77-1.8*T), [.25, 0., 0.], out_dot=.45)
                inner = groom.lock(xyz(0., .55+.4*T, -.77-1.8*T), [.25, 0., 0.], out_dot=.45)
                inward = groom.lock(xyz(-.4, .74+.27*T, -.77-1.8*T), [.25, 0., 0.], out_dot=-.45)
                if with_underlay:
                    backing = groom.lock(xyz(0., .9+.4*T, -.5-1.8*T), [.25, 0., 0.])
                layout, trace = groom.trace()
                self.assertTrue(layout.full_head)
                self.assertEqual(layout.lower_back, {outer.island_id})
                self.assertEqual(layout.underlay, {backing.island_id} if with_underlay else set())
                self.assertEqual(layout.excluded, {inner.island_id: "low", inward.island_id: "low"})
                self.assertIn(outer.island_id, [c.island_id for c in layout.main])
                self.assertEqual(layout.regions[outer.island_id], BACK)
                selected = trace["card_ids"] == outer.island_id
                self.assertTrue(selected.any())
                self.assertTrue((trace["regions"][selected] == BACK).all())
                np.testing.assert_allclose(trace["positions"][selected, 0, 2]/layout.radius, -.77)

    def test_segmented_hanging_back_locks(self):
        for scale in (.1, 1., 10.):
            with self.subTest(scale=scale):
                groom = Groom(scale)
                groom.fringe()
                upper = [groom.lock(xyz(x, 1., .7-2.7*T), [.38, 0., 0.])
                         for x in (-.55, .55)]
                # Both sides touch scalp locks, but only one side continues down.
                short = groom.lock(xyz(-.55, 1., -1.2-.6*T), [.18, 0., 0.])
                # Tip first, so attachment cannot depend on input order. The
                # upper tier alone is too shallow to pass the extension gate.
                tiers = [groom.lock(xyz(.55, 1., top+(tip-top)*T), [.18, 0., 0.], out_dot=0.)
                         for top, tip in ((-4.22, -4.8), (-2.45, -4.35), (-1.2, -2.55))]
                layout, trace = groom.trace(640)
                self.assertTrue(layout.full_head)
                self.assertEqual(layout.excluded, {short.island_id: "low"})
                self.assertEqual(layout.lower_back, {c.island_id for c in tiers})
                self.assertTrue(layout.lower_back <= {c.island_id for c in layout.main})
                for c in upper + tiers:
                    self.assertEqual(layout.regions[c.island_id], BACK)
                    paths = trace["positions"][trace["card_ids"] == c.island_id]
                    self.assertGreater(len(paths), 0)
                    np.testing.assert_allclose(paths[:, 0, 2], c.vertices[:, 2].max(), rtol=1.e-6)
                    np.testing.assert_allclose(paths[:, -1, 2], c.vertices[:, 2].min(), rtol=1.e-6)

    def test_shallow_back_chain_stays_excluded(self):
        groom = Groom()
        groom.fringe()
        groom.lock(xyz(0., 1., .7-2.7*T), [.38, 0., 0.])
        low = [groom.lock(xyz(0., 1., top-.8*T), [.18, 0., 0.]) for top in (-1.2, -1.8)]
        for with_orphan in (False, True):
            with self.subTest(with_orphan=with_orphan):
                # A much deeper but unattached island cannot qualify the shallow chain.
                if with_orphan:
                    low.append(groom.lock(xyz(0., 1., -3.3-1.5*T), [.18, 0., 0.]))
                layout = head_layout(groom.cards, radius=groom.r)
                self.assertTrue(layout.full_head)
                self.assertFalse(layout.lower_back)
                self.assertEqual(layout.excluded, {c.island_id: "low" for c in low})

    def test_origin_with_and_without_bangs(self):
        face = R * xyz(np.array([-1., 1.])[:, None, None], np.array([-.8, .5])[:, None],
                       np.array([-1., 1.])).reshape(-1, 3)
        swept = R * xyz(np.linspace(-1., 1., 11), np.linspace(-.25, 1.4, 11)[:, None],
                        2.4).reshape(-1, 3)
        origin = estimate_origin(swept)
        self.assertGreater(origin[1], face[:, 1].max())
        corrected = estimate_origin(swept, face_points=face)
        np.testing.assert_allclose(corrected, [origin[0], .08*R, .7*R])
        np.testing.assert_array_equal(estimate_origin(swept, face_points=face[:7]), origin)

        # In bounds, even an unusually high hair estimate must remain untouched.
        bangs = swept - [0., .85*R, 0.]
        origin = estimate_origin(bangs)
        self.assertTrue(face[:, 1].min() < origin[1] < face[:, 1].max())
        self.assertEqual(estimate_origin(bangs, face_points=face).tobytes(), origin.tobytes())

    def test_short_spikes_and_upward_ahoge(self):
        groom = Groom()
        bang = groom.lock(xyz(0., -1.28+.28*T, .11-.10*T), [.09, 0., 0.])
        fringe = trace_isolines([bang], np.zeros(3), count=64, steps=28, seed=7,
                                min_length=.15*R)["positions"]
        self.assertTrue(np.all(fringe[:, 0, 2] > fringe[:, -1, 2]))
        # A rear tie has an outward chord, but starts on the back slope.
        tie = groom.lock(xyz(0., .95+.55*T, .85+.30*T), [.10, 0., 0.])
        rear = trace_isolines([tie], np.zeros(3), count=64, steps=28, seed=7,
                              min_length=.15*R)["positions"]
        self.assertTrue(np.all(rear[:, 0, 2] > rear[:, -1, 2]))
        groom = Groom()
        for a in np.arange(12)*np.pi/6:
            rho = .75 + .48*T
            groom.lock(xyz(rho*np.cos(a), rho*np.sin(a), .94-.18*T),
                       .16*np.array([-np.sin(a), np.cos(a), 0.]), out_dot=.35)
        tuft = groom.lock(xyz(0., -.34*T**2, 1.32+.44*T), [.09, 0., 0.])
        layout, trace = groom.trace()
        self.assertTrue(layout.full_head)
        self.assertFalse(layout.excluded)
        self.assertEqual(set(trace["card_ids"]), set(range(1, len(groom.cards))))
        paths = trace["positions"][trace["card_ids"] == tuft.island_id] / layout.radius
        np.testing.assert_allclose(paths[:, 0, 2], 1.32, atol=1.e-6)
        self.assertTrue(np.all(paths[:, 0, 2] < paths[:, -1, 2]))
        self.assertTrue(np.all(np.linalg.norm(paths[:, 0], axis=1) <
                               np.linalg.norm(paths[:, -1], axis=1)))

    def test_helical_ringlets(self):
        for degrees in (270, 300, 315):
            groom = Groom()
            t = np.linspace(0., 1., 65)
            a = np.deg2rad(degrees)*t
            ringlet = groom.lock(xyz(.37*np.cos(a), 1.+.37*np.sin(a), .14-.24*t),
                                 xyz(.08*np.cos(a), .08*np.sin(a), 0.))
            trace = trace_isolines([ringlet], np.zeros(3), count=96, steps=48, seed=7,
                                   min_length=.25*R)
            p = trace["positions"]/R
            self.assertEqual(len(p), 96)
            self.assert_no_folds(p)
            angles = np.unwrap(np.arctan2(p[..., 1]-1., p[..., 0]), axis=1)
            self.assertTrue((np.diff(angles, axis=1) > 0.).all())
            np.testing.assert_allclose(angles[:, -1]-angles[:, 0], a[-1], atol=1.e-5)

    def test_temple_wraps_are_not_twin_braids(self):
        for shape, dx, dy, top, drop in (
            ("temple wrap", .45, 1.28, .98, .81),
            ("high tips", .20, 1., 1.4, 1.25),
            ("equal depth and height", .20, 1.2, .96, 1.2),
            ("diagonal across both axes", .63, 1.09, 1.04, 1.21),
        ):
            with self.subTest(shape=shape):
                groom = Groom()
                groom.curtains()
                wraps = [groom.lock(xyz(side*(.96-dx*T), -.41+dy*T, top-drop*T), [.1, 0., 0.])
                         for side in (-1., 1.)]
                layout = head_layout(groom.cards, radius=R)
                self.assertTrue({c.island_id for c in wraps} <= {c.island_id for c in layout.cap})
                self.assertFalse(band_cards(layout))
                hanging = groom.twin_bands()
                self.assertEqual(band_cards(head_layout(groom.cards, radius=R)), hanging)

    def test_headband_and_surface_bound_twin_braids(self):
        groom = Groom()
        groom.curtains()
        left = groom.lock(xyz(-1., -.4+.18*T, .72-2.1*T), [0., .12, 0.])
        self.assertFalse(band_cards(head_layout(groom.cards, radius=R)))
        right = groom.lock(xyz(1., -.4+.18*T, .72-2.1*T), [0., .12, 0.])
        layout, _ = groom.trace()
        self.assertFalse(braid_paths(layout, "AUTO", None, .12*R, 0.))
        self.assertEqual(band_cards(layout, include_main=True), [left, right])
        left, right = groom.twin_bands()
        layout, _ = groom.trace()
        self.assertEqual(band_cards(layout), [left, right])
        paths = braid_paths(layout, "AUTO", None, .12*R, 0.)
        self.assertEqual(len(paths), 2)
        for card, path in zip((left, right), paths):
            self.assertEqual(path.shape, (61, 3))
            self.assertTrue((np.diff(path[:, 2]) < 0.).all())
            lifted = strip_path(layout, card, .02*R)
            np.testing.assert_allclose(np.linalg.norm(lifted-path, axis=1), .02*R)
        options = dict(width=.12*R, pitch=.36*R, per_path=90, seed=11, head_radius=R,
                       return_spines=True)
        plaits = weave(paths, **options)
        anchors = bind_braid_spines(plaits["spines"], [left, right])
        vertices = np.vstack([c.vertices for c in groom.cards])
        a, b, c = (vertices[anchors[k]] for k in ("edge_a", "edge_b", "face_c"))
        edge = a + anchors["edge_t"][..., None]*(b-a)
        result = edge + anchors["face_t"][..., None]*(c-edge)
        np.testing.assert_allclose(result, plaits["spines"], atol=1.e-6, rtol=0.)
        np.testing.assert_array_equal(np.bincount(plaits["bundle_id"]), [30]*6)

        # A transverse arch takes precedence even when side strips are present.
        angle = np.linspace(-1.55, 1.55, 61)
        arch = groom.lock(xyz(np.sin(angle), 0., .3+np.cos(angle)), [0., .12, 0.])
        layout, _ = groom.trace()
        self.assertIs(band_card(layout), arch)
        self.assertEqual(band_cards(layout), [arch])
        guide, = braid_paths(layout, "AUTO", None, .12*R, 0.)
        expected, = fitted_paths(layout, arch.vertices/R, .12*R, 0.)
        np.testing.assert_array_equal(guide, expected)
        data = weave([guide], **options)
        plies = [data["positions"][data["bundle_id"] == i].mean(0) for i in range(3)]
        # Across the XZ arch, Y is lateral. The other transverse direction
        # determines which ply passes over its neighbour at a crossing.
        normal = np.cross([0., 1., 0.], np.gradient(data["spines"][0], axis=0))
        crossings = []
        for other in plies[1:]:
            delta = plies[0]-other
            ix = np.flatnonzero(np.diff(np.sign(delta[:, 1])))
            crossings.extend(zip(ix, np.sign((delta[ix]*normal[ix]).sum(1))))
        self.assertGreater(len(crossings), 12)
        self.assertTrue(np.all(np.diff([sign for _, sign in sorted(crossings)]) != 0))
        bends = np.array([[[0., 0., 0.], [1., y, 0.], [2., 0., 0.]] for y in (.1, .35)])
        original = bends.copy()
        ease_crossovers(bends)
        np.testing.assert_array_equal(bends[0], original[0])
        np.testing.assert_array_equal(bends[:, [0, -1]], original[:, [0, -1]])
        self.assertLess(2*np.degrees(np.arctan(bends[1, 1, 1])), 36.)

    def test_black_hair_and_red_accent(self):
        groom = Groom()
        groom.curtains()
        red = groom.lock(xyz(.65, -.84, 1.02-1.7*T), [.16, 0., 0.], slot=1)
        textures = {0: np.full((2, 2, 3), .02), 1: np.full((2, 2, 3), [.75, .06, .05])}
        layout, trace = groom.trace(textures=textures)
        masks = accent_masks(layout.main, textures, .13)
        self.assertEqual(set(masks), {red.island_id})
        self.assertTrue(masks[red.island_id].all())
        ids = trace["card_ids"]
        mapping = {c.island_id: c.material_index for c in layout.main}
        raw = sample_card_textures(textures, ids, mapping, trace["strand_uvs"])
        accent = ids == red.island_id
        self.assertTrue(accent.any() and (~accent).any())
        self.assertTrue((trace["regions"] == ACCENT).any())
        self.assertTrue(accent[trace["regions"] == ACCENT].all())
        np.testing.assert_allclose(raw[~accent], .02)
        np.testing.assert_allclose(raw[accent], np.broadcast_to(textures[1][0, 0], raw[accent].shape))
        rgb, _ = calibrate(raw, regions=trace["regions"])
        self.assertLessEqual(rgb[~accent].mean(), .035)
        self.assertTrue((rgb[accent, :, 0] - rgb[accent, :, 1:].max(2) > .6).all())

    def test_extreme_scale_equivariance(self):
        def run(scale):
            groom = Groom(scale)
            groom.pony()
            layout, trace = groom.trace(estimate_radius=True)
            self.assertTrue(layout.full_head)
            volume, shaped, tied, crown, bridges = finish(layout, trace)
            self.assertGreater(len(tied), 0)
            self.assertGreater(len(bridges[0]), 0)
            return (layout.radius, trace["positions"], volume.offset, shaped, crown["positions"])

        reference = run(1.)
        for scale in (.1, 10.):
            with self.subTest(scale=scale):
                for actual, expected in zip(run(scale), reference):
                    np.testing.assert_allclose(actual/scale, expected, rtol=0., atol=1.e-5)
