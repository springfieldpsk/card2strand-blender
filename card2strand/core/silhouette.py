"""Gather tied locks and redistribute loose length across thin rear corridors."""
from __future__ import annotations

import numpy as np


def smooth(t: np.ndarray | float) -> np.ndarray:
    t = np.clip(t, 0., 1.)
    return t*t*(3-2*t)


def tail_groups(p: np.ndarray) -> list[np.ndarray]:
    """Find concentrated locks flaring out from a rear or lateral tie.

    Coordinates are head radii. A narrow group must also project beyond the
    skull. This avoids contracting straight hair that shares a top parting.
    """
    length = np.linalg.norm(np.diff(p, axis=1), axis=2).sum(1)
    root = p[:, 0]
    out = np.linalg.norm(p[..., :2], axis=2)
    outer = (out.max(1) > 1.48) & (root[:, 2] > -.72) & (length > 1.50)
    seeds = outer & (out[:, 0] > .78) & (out[:, 0] < 1.75) & (root[:, 1] > -.45)
    minimum = max(8, int(.08 * len(p)))
    groups = []
    for _ in range(4):
        if seeds.sum() < minimum:
            break
        # Locate modes by a small voxel vote, then refine in continuous space.
        cells, freq = np.unique(np.floor(root[seeds]/.25), axis=0, return_counts=True)
        center = (cells[freq.argmax()] + .5)*.25
        for _ in range(3):
            distance = np.linalg.norm(root-center, axis=1)
            long = length > (1.50 if abs(center[0]) > .45 else 1.85)
            nearby = seeds & long & (distance < .37)
            if not nearby.any():
                break
            center = np.median(root[nearby], axis=0)
        distance = np.linalg.norm(root-center, axis=1)
        long = length > (1.50 if abs(center[0]) > .45 else 1.85)
        nearby = seeds & long & (distance < .37)
        seeds &= distance > .50
        if nearby.sum() < minimum:
            continue
        radial = center[:2] / max(.1, np.linalg.norm(center[:2]))
        depth = p[..., :2] @ radial
        reach = depth[nearby].max(1)
        projection = np.median(reach - depth[nearby, 0])
        spread = np.median(distance[nearby])
        x_root_span = np.ptp(np.percentile(root[nearby, 0], [10, 90]))
        if center[2] > -.30:
            if np.median(reach) < 1.62 or projection < .45 or spread >= .28 or x_root_span >= .50:
                continue
            eligible = outer & long & (root[:, 2] > -.30)
        else:
            # A loose nape curtain can project well beyond the skull. Require
            # a pinched attachment and a flare below it unless already tiny.
            if np.median(reach) < 1.65 or projection < .65 or spread >= .18 or x_root_span >= .32:
                continue
            x_mid_span = np.ptp(np.percentile(p[nearby, p.shape[1]//2, 0], [10, 90]))
            if x_root_span >= .20 and x_mid_span <= 1.15 * max(x_root_span, .05):
                continue
            eligible = outer & long
        tied = eligible & (distance < .70) & (depth.max(1) > 1.40)
        if not tied.any():
            continue
        # A few supporting panels begin farther along the same path.
        spine = np.median(p[tied], axis=0)
        near = np.full(len(p), np.inf)
        for knot in spine[:max(2,len(spine)//2)]:
            near = np.minimum(near, np.linalg.norm(root-knot, axis=1))
        tied |= eligible & (near < .52) & (depth[:, 0] > 1.15)
        groups.append(np.flatnonzero(tied))
        outer &= ~tied
        seeds &= ~tied
    return groups


def gather(
    p: np.ndarray,
    strength: float,
    rng: np.random.Generator,
    fullness: float = 0.,
    curl: float = 0.,
) -> np.ndarray:
    """Move bundles towards a rolling median spine in the local cross-section."""
    spine = np.median(p, axis=0)
    for _ in range(2):
        spine[1:-1] = .25*(spine[:-2]+2*spine[1:-1]+spine[2:])
    axis = np.gradient(spine, axis=0)
    axis /= np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), 1.e-7)
    # Find a longitudinal correspondence with the spine. Near a curled tip
    # do not collapse curls by matching directly to a single terminal point.
    distance = np.linalg.norm(np.diff(spine, axis=0), axis=1)
    arc = np.r_[0., np.cumsum(distance)]
    offset = p-spine
    along = (offset*axis).sum(2)
    arc_p = np.clip(arc+.7*along, 0., arc[-1])
    target = np.stack([np.interp(arc_p, arc, col) for col in spine.T], axis=2)
    t = np.linspace(0., 1., p.shape[1])[None, :]
    delta = target-p
    delta -= .70*(delta*axis).sum(2, keepdims=True)*axis
    # Fill the inside of broad groups with a minority of more strongly
    # gathered hairs while keeping their original card-level sweep.
    mix = rng.random((len(p), 1))
    weight = (.035 + 1.08*mix**3)*strength
    # A free taper preserves the rolled ends, and the tie is undisturbed.
    weight = weight*smooth((t-.06)/.31)*(1-.39*smooth((t-.82)/.18))
    change = delta*weight[..., None]
    for _ in range(3):
        change[:, 1:-1] = .25*(change[:, :-2]+2*change[:, 1:-1]+change[:, 2:])
    if fullness or curl:
        change += tail_shape(p+change, target, axis, t, mix, fullness, curl)
    return p+change


def tail_shape(
    p: np.ndarray,
    target: np.ndarray,
    axis: np.ndarray,
    t: np.ndarray,
    mix: np.ndarray,
    fullness: float,
    curl: float,
) -> np.ndarray:
    """Inflate the cross-section and continue each lock's existing bend.

    Work on the gathered field, so core fibres keep bridging neighbouring
    panels. Keep the attachment, rather than scaling world coordinates.
    """
    offset = p-target
    along = (offset*axis).sum(2,keepdims=True)
    radial = offset-along*axis
    norm = np.linalg.norm(radial, axis=2, keepdims=True)
    # Use a soft bound so individual stray locks cannot drive the outline.
    swell = smooth((t-.075)/.31)*(1-.65*smooth((t-.77)/.23))
    change = fullness*.38*radial/np.sqrt(1+(norm/1.12)**2)
    change *= (swell*(1.14-.40*mix))[...,None]
    if curl:
        # Measure the bending plane on the distal arc, not the short
        # staggered terminal segment. Integrate rotated unit directions.
        def unit(v: np.ndarray) -> np.ndarray:
            return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1.e-9)
        m = p.shape[1]-1
        a,b,c = (max(0,round(m*f)) for f in (.58,.77,.96))
        incoming = unit(p[:,b]-p[:,a])
        outgoing = unit(p[:,c]-p[:,b])
        cross = np.cross(incoming,outgoing)
        plane = unit(cross)[:,None]
        turning = np.arccos(np.clip((incoming*outgoing).sum(1),-1.,1.))[:,None]
        # Ease off as the measured bend passes 45 degrees. A hook already
        # turning through a right angle needs no further rotation.
        power = smooth(turning/.85)*(1-smooth((turning-.78)/.78))
        ramp = smooth((t[:,1:]-.69)/.31)
        angle = (curl*.78*power*ramp*(1.15-.30*mix))[...,None]
        d = np.diff(p,axis=1)
        parallel = plane*np.sum(d*plane,axis=2,keepdims=True)
        rotated = (np.cos(angle)-1)*(d-parallel)+np.sin(angle)*np.cross(plane,d)
        change[:,1:] += np.cumsum(rotated,axis=1)
        # A shared hook should taper into individual fibres. Stagger the
        # terminal arc length gently along its tangent, never across the curl.
        tip = unit(np.sum((d+rotated)[:,-2:],axis=1))
        variation = np.sin(91.*mix) + .5*np.sin(43.*mix)
        reach = np.minimum(.16, np.linalg.norm(d[:,-3:],axis=2).sum(1,keepdims=True)*.32)
        change += (curl*variation*reach*smooth((t-.79)/.21))[...,None]*tip[:,None]
    for _ in range(2):
        change[:,1:-1] = .25*(change[:,:-2]+2*change[:,1:-1]+change[:,2:])
    return change


def _transport(x: np.ndarray, z: np.ndarray, weights: np.ndarray, sigma: float = .145) -> np.ndarray:
    """Monotone mass transport from a rear histogram to its smoothed density."""
    bins = np.linspace(-2.5, 2.5, 221)
    levels = np.linspace(-3.4, 1.6, 51)
    density, _, _ = np.histogram2d(z, x, bins=(levels, bins), weights=weights)
    for _ in range(3):
        d = np.pad(density, ((1,1),(0,0)), mode='edge')
        density = (d[:-2]+2*d[1:-1]+d[2:])*.25
    dx = bins[1]-bins[0]
    k = np.arange(-24, 25)*dx
    kernel = np.exp(-.5*(k/sigma)**2)
    kernel /= kernel.sum()
    shift = np.zeros_like(density)
    centers = bins[:-1] + dx/2
    for i, row in enumerate(density):
        if row.sum() < 8:
            continue
        target = np.convolve(row, kernel, mode="same")
        c = row.cumsum()-.5*row
        gc = target.cumsum()-.5*target
        shift[i] = np.interp(c, gc, centers)-centers
        # Do not grow the outer silhouette just to close an interior gap.
        shift[i] *= smooth(np.minimum(c,c[-1]-c)/(.11*row.sum()))
    for _ in range(2):
        shift[1:-1] = (shift[:-2]+2*shift[1:-1]+shift[2:])*.25
    ix = np.clip((x-centers[0])/dx,0.,len(centers)-1.001)
    iz = np.clip((z-levels[0])/(levels[1]-levels[0])-.5,0.,len(shift)-1.001)
    i,j = ix.astype(int),iz.astype(int)
    def sample(row: np.ndarray) -> np.ndarray:
        return (1-(ix-i))*shift[row,i]+(ix-i)*shift[row,i+1]
    return np.clip(sample(j)*(1-(iz-j))+sample(j+1)*(iz-j), -.14, .14)


def fill_gaps(p: np.ndarray, strength: float, rng: np.random.Generator) -> np.ndarray:
    """Spread neighbouring curves into underpopulated rear columns, by height."""
    x,y,z = p.transpose(2,0,1)
    visible = smooth((y-.30)/.52)*smooth((1.2-z)/.68)*smooth((z+2.9)/1.7)
    step = np.abs(np.gradient(z, axis=1))
    move = _transport(x.ravel(), z.ravel(), (visible*step).ravel()).reshape(x.shape)
    # Where the input contains no samples at all, transport alone can
    # leave a discrete jump. Feather the interior with coherent sub-locks.
    t = np.linspace(0., 1., p.shape[1])
    inner = smooth((1.18-np.abs(x))/.60)
    spread = np.clip(rng.normal(size=(len(p),1)), -2., 2.)
    move += inner * spread * .038 * np.sin(1.8*t + rng.uniform(0.,np.pi,(len(p),1)))
    move *= visible * smooth(t/.22)
    for _ in range(2):
        move[:, 1:-1] = .25*(move[:, :-2]+2*move[:, 1:-1]+move[:, 2:])
    q = p.copy()
    q[..., 0] += move*strength
    return q


def shape_back(
    points: np.ndarray,
    mask: np.ndarray,
    radius: float,
    *,
    gather_strength: float,
    gap_strength: float,
    seed: int,
    fullness: float = 0.,
    curl: float = 0.,
) -> tuple[np.ndarray, np.ndarray]:
    ids = np.flatnonzero(mask)
    p = points[ids]/radius
    groups = tail_groups(p)
    free = np.ones(len(p), bool)
    rng = np.random.default_rng(seed)
    for group in groups:
        free[group] = False
        if gather_strength or fullness or curl:
            p[group] = gather(p[group], gather_strength, rng, fullness, curl)
    if gap_strength and free.sum() > 8:
        p[free] = fill_gaps(p[free], gap_strength, rng)
    result = points.copy()
    result[ids, 1:] = p[:, 1:]*radius
    return result, ids[~free]
