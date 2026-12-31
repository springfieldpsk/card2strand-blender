"""Fit a transverse arch from source panels and weave independent plaits."""
import numpy as np

from .crown import fit_dome
from .geometry import TriangleMeshQuery, _barycentric_weights_batch
from .guides import resample
from .silhouette import smooth


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1.e-12)


def band_card(layout):
    """A narrow continuous strip over both temples, distinct from a skull cap."""
    best, chosen = 0., None
    for card in layout.cap + layout.main:
        p = card.vertices/layout.radius
        lo, hi = p.min(0), p.max(0)
        if (len(p) < 16 or lo[0] > -.72 or hi[0] < .72 or
                lo[2] < -.12 or hi[2] < .95 or hi[1]-lo[1] > 1.15):
            continue
        theta = np.arctan2(p[:, 0], p[:, 2]-.30)
        # Verify that the strip arches down on both sides, and has a
        # bounded front-to-back thickness at each occupied latitude.
        slices = [p[np.abs(theta-t)<.16] for t in np.linspace(-1.35, 1.35, 11)]
        if any(not len(section) for section in slices):
            continue
        width = np.median([np.ptp(np.percentile(section[:,1],[10,90])) for section in slices])
        if width > .40 or max(slices[0][:,2].min(), slices[-1][:,2].min()) > .68:
            continue
        score = np.ptp(p[:,0])/(.2+width)
        if score > best:
            chosen, best = card, score
    return chosen


def band_panel(layout):
    """Return the detected strip in head radii."""
    card = band_card(layout)
    return None if card is None else card.vertices/layout.radius


def fitted_paths(layout, panel, width, outset):
    """One continuous band from ear to ear; embed the two ends in the shell."""
    r = layout.radius
    axes = fit_dome(layout)/r
    u = panel.copy()
    u[:, 2] -= .30
    theta = np.arctan2(u[:,0]/axes[0], u[:,2]/axes[2])
    a = np.linspace(*np.percentile(theta, [.5,99.5]), 101)
    kernel = np.exp(-.5*((a[:,None]-theta[None,:])/.115)**2)
    y = (kernel@u[:,1])/kernel.sum(1)
    y = np.clip(y, -.8*axes[1], .65*axes[1])
    transverse = np.sqrt(1-(y/axes[1])**2)
    surface = np.column_stack([axes[0]*np.sin(a)*transverse,y,axes[2]*np.cos(a)*transverse])
    normal = _unit(surface/(axes**2))
    # Lift over nearby lock surfaces, instead of burying the plait in bangs.
    cloud = np.vstack([c.vertices for c in layout.main])/r
    cloud[:,2] -= .30
    lift = np.zeros(len(surface))
    for i,(pt,n) in enumerate(zip(surface, normal)):
        delta = cloud - pt
        h = delta@n
        near = (np.linalg.norm(delta-h[:,None]*n,axis=1) < .17) & (np.abs(h) < .18)
        if near.any():
            lift[i]=max(0., np.percentile(h[near], 86))
    for _ in range(12):
        lift[1:-1] = .25*(lift[:-2]+2*lift[1:-1]+lift[2:])
    t = np.linspace(0.,1.,len(a))
    ends = smooth(np.minimum(t,1-t)/.095)
    offset = .63*lift + outset/r + width/r*(.145 - .45*(1-ends))
    path = surface+offset[:,None]*normal
    path[:,2] += .30
    return [path*r]


def braid_paths(layout, mode, guides, width, outset):
    if mode == "OFF":
        return []
    if mode == "CURVE":
        if not guides:
            raise ValueError("Provide one or more open braid guides.")
        return guides
    if not layout.full_head:
        return []
    panel = band_panel(layout)
    return fitted_paths(layout, panel, width, outset) if panel is not None else []


def _transport(path, origin):
    tangent = _unit(np.gradient(path,axis=0))
    side = np.empty_like(path)
    n = path[0]-origin
    if np.linalg.norm(np.cross(tangent[0],n)) < 1.e-6:
        n = np.eye(3)[np.argmin(abs(tangent[0]))]
    side[0] = _unit(np.cross(tangent[0],n))
    for i in range(1,len(path)):
        v = side[i-1]-tangent[i]*np.dot(tangent[i],side[i-1])
        if np.linalg.norm(v)<1.e-6 or np.dot(tangent[i],tangent[i-1]) < .3:
            raise ValueError("Braid guide turns too sharply. Smooth or widen the bend.")
        side[i] = _unit(v)
    return side, np.cross(side, tangent)


def _variation(rng, t, knots):
    """Bounded, smooth fluctuations with a repeatable seed."""
    knots = max(3, int(knots))
    x = t*(knots-1)
    i = np.minimum(x.astype(int), knots-2)
    samples = rng.uniform(-1.,1.,knots)
    return samples[i] + (samples[i+1]-samples[i])*smooth(x-i)


def weave(paths, *, width, pitch, per_path, seed, head_radius, variation=0., end_stagger=0.,
          return_spines=False):
    """Weave three plies, optionally retaining each guide before fibre staggering."""
    if per_path < 3 or width <= 0 or pitch <= 0 or not paths:
        raise ValueError("Braid needs positive width, pitch, three fibres and an open path.")
    lengths = [np.linalg.norm(np.diff(path,axis=0),axis=1).sum() for path in paths]
    if min(lengths) < 2.*width:
        raise ValueError("Braid guide is too short for this width.")
    pitch = max(pitch, 2.05*width)
    cycles = np.clip(np.asarray(lengths)/pitch, 1., 16.)
    steps = int(np.ceil(cycles.max()*24))+1
    t = np.linspace(0., 1., steps)[None,:]
    rng = np.random.default_rng(seed)
    detail = np.random.default_rng(seed+153)
    if end_stagger > 0.:
        end_stagger = min(end_stagger, 1.)
        end_rng = np.random.default_rng(seed+211)
    bunch = np.arange(per_path) % 3
    positions, tones, widths, labels = [], [], [], []
    spines = []
    taper = .48+.52*smooth(np.minimum(t,1-t)/.09)
    for i, guide in enumerate(paths):
        path = resample(guide, steps)
        if return_spines:
            spines.append(path)
        side, normal = _transport(path,np.array([0.,0.,.30*head_radius]))
        # Preserve individual fibres within a bundle, including at crossovers.
        distance = t
        size, roll, loft = 1., 0., 0.
        if variation:
            # Share a strictly positive pitch field between the three plies.
            # Re-normalise the integral so cycle count and endpoints survive.
            beats = round(2*cycles[i])+1
            speed = 1.+.37*variation*_variation(detail,t,beats)
            distance = np.cumsum(speed,axis=1)-speed[:,:1]
            distance /= distance[:,-1:]
            size = 1.+.20*variation*_variation(detail,t,beats)
            roll = .43*variation*_variation(detail,t,beats//2)
            loft = .055*variation*_variation(detail,t,beats//2)
        phase = 2*np.pi*(cycles[i]*distance + bunch[:,None]/3)
        radius = np.sqrt(rng.random((per_path,1)))
        angle = rng.uniform(0.,2*np.pi,(per_path,1)) + 1.7*t
        spread = radius*(.218 + .010*np.sin(phase*2))
        x = .282*np.sin(phase) + spread*np.cos(angle)
        z = .16*np.sin(phase*2) + .72*spread*np.sin(angle)
        if variation:
            # Stagger the outer edges and loosen a small halo without
            # reversing an over/under pass or breaking strand continuity.
            weight = variation*radius**6
            drift = detail.uniform(0.,2*np.pi,(per_path,1))
            x += .065*weight*np.sin(phase*.62+drift)
            z += .055*weight*np.cos(phase*.62+drift)
            x,z = x*np.cos(roll)-z*np.sin(roll), z*np.cos(roll)+x*np.sin(roll)+loft
        locations = path + (width*taper*size)[...,None]*(x[...,None]*side+z[...,None]*normal)
        tone = rng.uniform(.68,1.06,(per_path,1))*(.86+.14*np.cos(2*phase))
        fibre_width = taper*rng.uniform(.75,1.16,(per_path,1))
        if end_stagger > 0.:
            # Trim the completed weave, including its pitch and roll fields,
            # so all plies still cross at the same physical guide positions.
            # Limit the inset to a fraction of a beat even on long braids.
            limit = min(.085, .16/cycles[i])*end_stagger
            start, end = end_rng.uniform(0., limit, (2, per_path, 1))
            u = np.clip(start + (1-start-end)*t, 0., 1.)*(steps-1)
            j = np.minimum(u.astype(int), steps-2)
            f = u-j
            rows = np.arange(per_path)[:,None]
            locations = ((1-f[...,None])*locations[rows,j] +
                         f[...,None]*locations[rows,j+1])
            tone = (1-f)*tone[rows,j] + f*tone[rows,j+1]
            surface_normal = _unit((1-f[...,None])*normal[j] + f[...,None]*normal[j+1])
            terminal = end_stagger*(1-smooth(np.minimum(t,1-t)/.14))
            tuck = .32*width*terminal*end_rng.uniform(.8,1.2,(per_path,1))
            locations -= tuck[...,None]*surface_normal
            fibre_width *= 1-.70*terminal
        positions.append(locations)
        tones.append(tone)
        widths.append(fibre_width)
        labels.append(bunch+3*i)
    result = dict(positions=np.vstack(positions), tone=np.vstack(tones), width=np.vstack(widths),
                  bundle_id=np.concatenate(labels).astype(np.int32), cycles=cycles)
    if return_spines:
        result["spines"] = np.asarray(spines, dtype=np.float64)
        result["path_id"] = np.repeat(np.arange(len(paths), dtype=np.int32), per_path)
    return result


def bind_braid_spines(spines, cards) -> dict:
    """Bind each head-local guide sample once for all three plies.

    Index the returned arrays by weave's path_id to share Surface Follow anchors.
    The difference between woven positions and spine_base gives the fibre offsets
    to project onto the lift, drift and extension axes.
    """
    spines = np.asarray(spines, dtype=np.float64)
    if spines.ndim != 3 or spines.shape[-1] != 3:
        raise ValueError("Braid spines must have shape (paths, steps, 3).")
    shape = spines.shape[:2]
    vertices, triangles, indices = [], [], []
    offset = 0
    for card in cards:
        vertices.append(card.vertices)
        triangles.append(np.asarray(card.faces, dtype=np.int32) + offset)
        indices.append(card.source_indices if card.source_indices is not None
                       else offset + np.arange(len(card.vertices), dtype=np.int32))
        offset += len(card.vertices)
    if not any(len(f) for f in triangles):
        raise ValueError("Braid binding requires at least one source triangle.")
    verts = np.vstack(vertices).astype(np.float64, copy=False)
    faces = np.vstack(triangles)
    src_ids = np.concatenate(indices).astype(np.int32, copy=False)

    # Both NumPy projections guard squared double areas at 1e-16. Work in
    # smaller units if a fine tessellation would trip that absolute cutoff.
    a, b, c = verts[faces].transpose(1, 0, 2)
    area2 = np.linalg.norm(np.cross(b-a, c-a), axis=1)
    valid = area2 > 0.
    if not valid.any():
        raise ValueError("Braid binding requires a non-degenerate source triangle.")
    faces = faces[valid]
    smallest = area2[valid].min()
    scale = np.sqrt(smallest) if smallest <= 1.e-8 else 1.
    if scale != 1.:
        verts = verts / scale
        spines = spines / scale

    query = TriangleMeshQuery(verts, faces)
    cp, _, _, fids = query.nearest_surface(spines.reshape(-1, 3))
    tri = faces[fids]
    a, b, c = verts[tri].transpose(1, 0, 2)
    _, v, w = _barycentric_weights_batch(cp, a, b, c)

    # The outer Mix leaves (1-w) for the edge, so B's final weight is v.
    face_t = np.clip(w, 0., 1.)
    edge_t = np.where(1. - w > 1.e-12, v / np.maximum(1. - w, 1.e-12), 0.)
    return dict(edge_a=src_ids[tri[:, 0]].reshape(shape),
                edge_b=src_ids[tri[:, 1]].reshape(shape),
                face_c=src_ids[tri[:, 2]].reshape(shape),
                edge_t=np.clip(edge_t, 0., 1.).reshape(shape).astype(np.float32),
                face_t=face_t.reshape(shape).astype(np.float32),
                spine_base=cp.reshape(spines.shape) * scale)
