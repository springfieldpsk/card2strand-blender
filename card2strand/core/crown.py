"""Combed scalp coverage and a rigid, three-point frame on the source cards.

All fit distances are fractions of the estimated head radius. Axes in the
generator's local coordinates are X right, -Y forward, Z up.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from .regions import Layout


def frame(vertices: np.ndarray) -> np.ndarray:
    """Right-handed basis at a spread-out triangle of upper scalp samples."""
    a, b, c = np.asarray(vertices, float)
    x = b - a
    z = np.cross(x, c - a)
    if np.linalg.norm(z) < 1e-10:
        raise ValueError("Crown anchors collapsed. Check the upper scalp in the bind pose.")
    x /= np.linalg.norm(x)
    z /= np.linalg.norm(z)
    return np.stack([x, np.cross(z, x), z])


def _supports(layout: Layout) -> tuple[np.ndarray, np.ndarray]:
    targets = ((-.68, -.23, .99), (.68, -.23, .99), (0, .66, 1.02))
    # Keep the rigid frame on one skinning island whenever it spans the crown.
    for card in sorted(layout.cap, key=lambda c: (-len(c.vertices), c.island_id)):
        if len(card.vertices) < 3:
            continue
        delta = card.vertices[:, None, :] / layout.radius - targets
        distance = np.sum(delta**2, axis=2)
        anchors = np.argmin(distance, axis=0)
        if np.any(distance[anchors, np.arange(3)] > .85**2):
            continue
        if card.source_indices is None:
            raise ValueError("Crown support requires source vertex indices.")
        ids = card.source_indices[anchors]
        tri = card.vertices[anchors]
        if (len(set(ids)) == 3 and
                np.linalg.norm(np.cross(tri[1]-tri[0], tri[2]-tri[0])) >= .15 * layout.radius**2):
            return ids, tri

    # Prefer the fitted cap surface over roots belonging to loose length panels.
    cards = layout.cap + layout.main
    points = np.vstack([c.vertices for c in cards])
    indices = np.concatenate([c.source_indices for c in cards])
    base = sum(len(c.vertices) for c in layout.cap)
    cost = np.zeros(len(points))
    cost[base:] = .08
    anchors = []
    for target in targets:
        distance = np.sum((points / layout.radius - target)**2, axis=1)
        anchors.append(int(np.argmin(distance + cost)))
    tri = points[anchors]
    if np.linalg.norm(np.cross(tri[1]-tri[0], tri[2]-tri[0])) < .15 * layout.radius**2:
        raise ValueError("Insufficient scalp support. Check Head Center or disable Generate Crown.")
    return indices[anchors], tri


def fit_dome(layout: Layout) -> np.ndarray:
    """Fit the upper envelope while ignoring high accessories and long tails."""
    p = np.vstack([c.vertices for c in layout.main + layout.cap]) / layout.radius
    rho = np.linalg.norm(p[:, :2], axis=1)
    zone = p[(p[:, 2] > .05) & (p[:, 2] < .84) & (rho < 1.23)]
    roof = p[(rho < .60) & (p[:, 2] > .7), 2]
    # Bounded quantiles are robust on heads missing one part of their shell.
    x, y = np.percentile(abs(zone[:, :2]), 96, axis=0) if len(zone) > 8 else (.95, 1.)
    top = np.percentile(roof, 98) if len(roof) else 1.35
    return np.array([np.clip(x, .81, 1.03), np.clip(y, .87, 1.08),
                     np.clip(top, 1.09, 1.46) - .30]) * layout.radius


def sample_crown_color(
    crown_positions: np.ndarray,
    main_positions: np.ndarray,
    main_colors: np.ndarray,
    radii: np.ndarray,
    radius: float,
    *,
    strength: float = 1.0,
) -> np.ndarray:
    """Interpolate linear root colour on a periodic ellipsoid grid."""
    roots = main_colors[:, :5]
    fallback = np.median(roots, axis=(0, 1)) if roots.size else np.zeros(3)
    if strength <= 0. or not len(main_positions) or not roots.size:
        return np.broadcast_to(fallback, (*crown_positions.shape[:2], 3)).astype(np.float32).copy()

    origin = np.array([0., 0., .30*radius])
    q = (main_positions[:, :5]-origin)/radii
    upper = q[..., 2] > 0.
    nlon, nlat = 32, 21

    def corners(v: np.ndarray) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        rho = np.linalg.norm(v, axis=-1)
        lon = np.arctan2(v[..., 0], v[..., 2])
        lat = np.arcsin(np.clip(v[..., 1]/np.maximum(rho, 1.e-12), -1., 1.))
        x = (lon/np.pi+1.)*(nlon/2)
        y = (lat/np.pi+.5)*(nlat-1)
        i, j = x.astype(int), np.minimum(y.astype(int), nlat-2)
        dx, dy = x-i, y-j
        for col, wx in ((i, 1-dx), (i+1, dx)):
            for row, wy in ((j, 1-dy), (j+1, dy)):
                yield row*nlon + col % nlon, wx*wy

    # Splat into four neighbours, retaining confidence until after smoothing.
    bins = np.zeros((nlon*nlat, 4))
    colors = roots[upper]
    for index, weight in corners(q[upper]):
        for channel in range(3):
            bins[:, channel] += np.bincount(index, weight*colors[:, channel], minlength=len(bins))
        bins[:, 3] += np.bincount(index, weight, minlength=len(bins))

    # Chord distances wrap at the seam and merge all longitudes at each pole.
    lon, lat = np.meshgrid(np.linspace(-np.pi, np.pi, nlon, endpoint=False),
                           np.linspace(-np.pi/2, np.pi/2, nlat))
    directions = np.stack([np.cos(lat)*np.sin(lon), np.sin(lat),
                           np.cos(lat)*np.cos(lon)], axis=-1).reshape(-1, 3)
    blurred = np.exp((directions @ directions.T - 1.)/.22**2) @ bins
    prior = .05 + .0001*len(colors)
    grid = (blurred[:, :3] + prior*fallback)/(blurred[:, 3:] + prior)
    spatial = np.zeros_like(crown_positions, dtype=float)
    for index, weight in corners((crown_positions-origin)/radii):
        spatial += weight[..., None]*grid[index]
    return np.maximum(fallback*(1.-strength) + spatial*strength, 0.).astype(np.float32)


def temple_arc(
    phi: np.ndarray,
    side: np.ndarray,
    radii: np.ndarray,
    arch: np.ndarray | None,
    radius: float,
    *,
    part_depth: float = 0.,
) -> np.ndarray:
    """Angular displacement of the hairline in an ellipsoid cross-section."""
    if arch is None:
        # Leave a rounded ear recess and a small point in front of the ear.
        rim = (.16*np.exp(-((phi+.31)/.21)**2) -
               .13*np.exp(-((phi-.11)/.23)**2))
    else:
        # Project both halves of a detected transverse band onto the side
        # meridians. Follow its slope from the forehead down to the ear.
        a = (arch - np.array([0.,0.,.30*radius])) / radii
        turn = np.arctan2(np.abs(a[:,0]),a[:,2])
        angle = np.arcsin(np.clip(a[:,1],-1.,1.))
        order = np.argsort(angle)
        levels = np.linspace(-.85,.38,80)
        border = np.interp(levels,angle[order],turn[order])
        for _ in range(14):
            border[1:-1] = .25*(border[:-2]+2*border[1:-1]+border[2:])
        edge = np.interp(phi,levels,border)
        if part_depth > 0.:
            edge += .045*part_depth
        rim = np.clip(edge+.16-1.53, -.78,.05)
        rim *= np.clip((.16-phi)/.25,0.,1.)
    return rim*side**2.8


def front_profile(
    points: np.ndarray,
    radii: np.ndarray,
    radius: float,
    theta: np.ndarray,
    phi: np.ndarray,
) -> np.ndarray:
    """Measure the broad ridge of raised front roots in ellipsoid space."""
    root = points[:, :max(2, points.shape[1]//4)].reshape(-1,3)
    q = (root-[0.,0.,.30*radius])/radii
    rho = np.linalg.norm(q,axis=1)
    lat = np.arcsin(np.clip(q[:,1]/np.maximum(rho,1.e-9),-1.,1.))
    lon = np.arctan2(q[:,0],q[:,2])
    take = (rho>.91)&(rho<1.17)&(lat>-.85)&(lat<-.16)&(np.abs(lon)<1.25)
    centers = np.linspace(-1.25,1.25,33)
    height = np.zeros_like(centers)
    edge = np.full_like(centers,-.52)
    for j,mid in enumerate(centers):
        near = take & (np.abs(lon-mid) < .105)
        if near.sum() < 5:
            continue
        # Use only the rear lip of overlapping bangs. The ends below
        # this patch may be intentionally swept forward or transparent.
        edge[j] = np.percentile(lat[near],93)
        patch = near & (lat>edge[j]-.15)
        height[j] = np.clip(np.percentile(rho[patch],90)-1.,0.,.10)
    for _ in range(5):
        for field in (height,edge):
            field[1:-1] = .25*(field[:-2]+2*field[1:-1]+field[2:])
    edge = np.interp(theta,centers,edge)
    height = np.interp(theta,centers,height)
    falloff = np.clip((1.20-np.abs(theta))/.45,0.,1.)
    u = phi-edge
    return height*falloff*np.exp(-np.square((u-.024)/np.where(u<0,.16,.36)))


def comb_dome(
    layout: Layout,
    *,
    count: int,
    steps: int,
    seed: int,
    parting: float = 0.,
    loft: float = 0.,
    softness: float = 0.,
    temples: float = 0.,
    band: np.ndarray | None = None,
    main: np.ndarray | None = None,
    part_depth: float = 0.,
) -> dict[str, Any]:
    """Stratified meridians with a swept part and feathered ends.

    Each lock travels from under the front roots over the fitted dome toward
    the nape. A gentle wave shared by neighbours keeps the arc coherent.
    """
    if not layout.full_head or count <= 0 or steps < 6:
        raise ValueError("A crown requires a full head and at least six points.")
    rng = np.random.default_rng(seed)
    ids, support = _supports(layout)
    radii = fit_dome(layout)
    t = np.linspace(0., 1., steps)[None, :]
    def rand() -> np.ndarray:
        return rng.uniform(-1., 1., (count, 1))
    across = 2 * (np.arange(count)[:, None] + rng.random((count, 1))) / count - 1
    side = np.abs(across)
    wave = np.sin(33*across + 1.8*np.sin(8*across))
    arch = np.sin(t*np.pi)
    start = -.85 + .31*side**1.6 + .065*rand() + .045*wave
    detail = np.random.default_rng(seed+19)
    if softness:
        # Stagger the cut-in over the forehead. Avoid a continuous ridge
        # of roots and keep their tips inside the front lock envelope.
        start += softness*(1-side**2)*detail.uniform(-.155,.065,(count,1))
    end = 1.45 + .09*rand() + .035*wave
    phi = start + (end - start)*t
    # Above the ears the hairline is high. Behind them it dives into the
    # nape before turning up toward the rear gathering point.
    turn = np.clip((phi + .16) / .88, 0., 1.)
    turn = turn**2 * (3 - 2*turn)
    theta = across * (1.53 + 1.61*turn*side**2)
    theta += side**6 * (.035*rand() + .025*wave) * arch
    # Open the seam gradually and comb the two sides back into one another.
    theta += (parting * (1-side**2) + .055*np.tanh(14*across)) * (1-t)**1.5
    rib = np.sin(98*across + 1.7*wave + 1.2*t)
    theta += (.012*rand() + .012*wave + .046*np.sin(5*across + 4*t))*arch
    if temples:
        rim = temple_arc(phi,side,radii,band,layout.radius,part_depth=part_depth)
        feather = detail.uniform(-.095,.075,(count,1))+.035*wave
        theta += temples*np.sign(across)*(rim + side**9*feather*(1-turn))
    direction = np.stack([np.cos(phi)*np.sin(theta), np.sin(phi),
                          np.cos(phi)*np.cos(theta)], axis=2)
    # The root and the far tip tuck under the main layer, with no loose loops.
    depth = (1.001 + loft + .006*rand() + .003*wave + .006*arch*rand() + .0017*rib
             - (.075-.05*side)*np.exp(-(t/.12)**2) - .030*t**6)
    # Narrow the lower skull toward the neck and tuck side roots under the
    # temple panels. Leave the upper third full to bridge UV seams.
    lower = np.clip((.12-direction[..., 2])/.9, 0., 1.)
    depth -= .064*lower**1.4 + .025*side**10*(1-turn)
    if softness and main is not None:
        # Meet raised locks gradually. Slight depth scatter gives the seam
        # a feathered boundary rather than lifting every fibre equally.
        ridge = front_profile(main,radii,layout.radius,theta,phi)
        depth += softness*ridge*detail.uniform(.41,.76,(count,1))
    if part_depth > 0.:
        # Across is the material coordinate, so the crease follows the swept
        # parting even when the seam is combed away from the centreline.
        def smooth(u: np.ndarray) -> np.ndarray:
            u = np.clip(u, 0., 1.)
            return u*u*(3 - 2*u)

        part_zone = smooth((phi + .34) / .30) * smooth((.78 - phi) / .35)
        crease = part_depth * np.exp(-(across / .075)**2) * part_zone
        depth -= .008 * crease
    p = direction * radii * depth[..., None]
    p[:, :, 2] += layout.radius * (.30 - .038 * t**3)
    if temples:
        for _ in range(3):
            scale = .21*temples*side[...,None]**3
            p[:,1:-1] += scale*(p[:,:-2]+p[:,2:]-2*p[:,1:-1])
    tone = (.72 + .15*rand() + .08*wave + .055*rib) * (.84 + .16*np.minimum(t*6, 1))
    width = (.95 + .16*rand()) * (.24 + .76*np.minimum(t*6, 1)) * (1-.88*t**4)
    if temples:
        edge = side**12*(1-turn)
        width *= 1-.62*temples*edge
    if softness:
        tone *= 1 + .30 * softness * np.exp(-((phi + .48) / .29)**2) * (1 - side**2)
    if part_depth > 0.:
        tone *= 1 - .22 * crease * (1 - .45 * t)
    return dict(positions=p, support=support, ids=ids, width=width, tone=tone,
                local=(p - support[0]) @ frame(support).T, radii=radii)


def splice_roots(
    crown: dict[str, Any],
    points: np.ndarray,
    radius: float,
    strength: float,
    seed: int,
    blocked: Callable[[np.ndarray], np.ndarray] | None = None,
    softness: float = 0.,
    part_depth: float = 0.,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Replace a share of meridians with fibres that continue real root tangents.

    Sweep backwards from the hairline in ellipsoid coordinates. Blend down
    onto the first portion of each traced lock and bury both ends. Return
    the source ids for the transition colour, without changing main roots.
    """
    rng = np.random.default_rng(seed)
    count, steps = crown["width"].shape
    amount = round(count*.34*strength)
    if not amount:
        return None
    origin = np.array([0., 0., .30*radius])
    axes = crown["radii"]
    a = (points[:,0]-origin)/axes
    b = (points[:,max(1,steps//9)]-origin)/axes
    depth = np.linalg.norm(a, axis=1)
    n = a/np.maximum(depth[:,None], 1.e-8)
    tangent = a-b
    tangent -= n*(n*tangent).sum(1, keepdims=True)
    length = np.linalg.norm(tangent, axis=1)
    tangent /= np.maximum(length[:,None], 1.e-8)
    valid = ((depth > .91) & (depth < 1.14) & (n[:,2] > .48) &
             (n[:,1] < .31) & (length > .026) & (tangent[:,2] > -.28))
    candidates = np.flatnonzero(valid)
    if not len(candidates):
        return None
    take = rng.choice(candidates, size=amount, replace=True)
    # Prefer to replace existing dome fibres crossing an accessory. Keep
    # the old meridian if the proposed continuation would also intersect.
    priority = rng.random(count)
    if blocked is not None:
        # Removing a complete run of neighbouring meridians would punch
        # a horizontal slit under the band. Tuck those fibres into an
        # adjacent shell first; only give up the unresolved ones.
        meridians = crown["positions"]
        hit = np.flatnonzero(blocked(meridians))
        for offset in (-.021, .021, -.042, .042, -.064, .064, -.088):
            if not len(hit):
                break
            q = meridians[hit]
            normal = (q-origin)/axes**2
            normal /= np.maximum(np.linalg.norm(normal, axis=2, keepdims=True), 1.e-8)
            trial = q + radius*offset*normal
            bad = blocked(trial)
            keep = hit[~bad]
            meridians[keep] = trial[~bad]
            sup = crown["support"]
            crown["local"][keep] = (trial[~bad]-sup[0]) @ frame(sup).T
            hit = hit[bad]
        priority[hit] += 1.
    dest = np.argsort(-priority)[:amount]
    normal, direction = n[take], tangent[take]
    sideways = np.cross(normal,direction)
    t = np.linspace(0.,1.,steps)[None,:]
    pivot = rng.uniform(.49,.67,(amount,1))
    u = (pivot-t)/pivot
    angle = u*rng.uniform(.54,.97,(amount,1))
    # Backtracking a swept bang in a straight line crosses the parting.
    # Follow the root tangent only locally, then turn onto the crown flow.
    meridian = np.array([0.,1.,0.])-normal*normal[:,1:2]
    meridian /= np.maximum(np.linalg.norm(meridian,axis=1,keepdims=True),1.e-8)
    turn = .095*np.tanh(np.maximum(angle,0.)/.095)
    arc_step = np.minimum(angle,0.)+turn
    walk = arc_step[...,None]*direction[:,None]+(angle-arc_step)[...,None]*meridian[:,None]
    if softness:
        # Match the orientation of a root already pointing backwards.
        # A long, progressive turn avoids hooks at transverse partings.
        alignment = (direction*meridian).sum(1)[:,None]
        orient = np.where(alignment < -.25, -1., 1.)
        along = np.minimum(angle,0.)+.32*np.tanh(np.maximum(angle,0.)/.32)
        sweep = direction[:,None]*along[...,None]
        sweep += meridian[:,None]*((angle-along)*orient)[...,None]
        walk += softness*(sweep-walk)
    theta = np.linalg.norm(walk,axis=2,keepdims=True)
    geodesic = np.cos(theta)*normal[:,None] + np.sinc(theta/np.pi)*walk
    # Smoothly reconcile unequal depths across overlapped strips. Gradually
    # tuck the loose end away before a wisp can cut across the face.
    lift = rng.uniform(-.006,.006,(amount,1))
    h = (.981 + lift + (depth[take,None]-.994)*np.exp(-15*u*u)
         - .058*np.maximum(u,0.)**3 - .095*np.minimum(u,0.)**2)
    splay = rng.normal(0.,.011,(amount,1))*np.sin(np.pi*t)
    if softness:
        # Sink oblique crossings below the shell before they can emerge
        # above another panel. Fade the rest into the traced hairline.
        oblique = (1-np.abs(alignment))*np.clip(u*4.,0.,1.)
        h += softness*(.013*np.exp(-24*u*u)-.052*oblique - .008*np.minimum(1.,np.abs(u)*4.))
        splay *= 1-.72*softness
    arc = geodesic*h[...,None]+sideways[:,None]*splay[...,None]
    # Blend the forward end onto the lock actual path. Match the lengths
    # directly rather than extending the arc into the eyebrow region.
    q = (points[take]-origin)/axes
    distance = np.cumsum(np.linalg.norm(np.diff(q,axis=1),axis=2), axis=1)
    distance = np.column_stack([np.zeros(amount),distance])
    after = np.clip((t-pivot)/(1-pivot),0.,1.)
    requested = np.minimum(distance[:,-1:], np.maximum(-angle,0.))
    # Interpolate segments using per-path offsets for a single search.
    gap = distance[:,-1].max()+1.
    start = np.arange(amount)[:,None]*gap
    i = np.searchsorted((distance+start).ravel(),requested+start,side="right")-1
    i = np.clip(i-np.arange(amount)[:,None]*steps,0,steps-2)
    rows = np.arange(amount)[:,None]
    f = (requested-distance[rows,i])/np.maximum(distance[rows,i+1]-distance[rows,i],1.e-8)
    strand = q[rows,i]+f[...,None]*(q[rows,i+1]-q[rows,i])
    follow = .88*after**2*(3-2*after)
    path = (arc*(1-follow[...,None])+strand*follow[...,None])*axes+origin
    for _ in range(3):
        path[:,1:-1] = .25*(path[:,:-2]+2*path[:,1:-1]+path[:,2:])
    def relax(p: np.ndarray, step: float | np.ndarray) -> None:
        for _ in range(6):
            p[:,1:-1] += step*(p[:,2:]+p[:,:-2]-2*p[:,1:-1])

    def valid_path(p: np.ndarray) -> np.ndarray:
        d = np.diff(p,axis=1)
        scale = np.linalg.norm(d,axis=2)
        unit = d/np.maximum(scale[...,None],1.e-10)
        ok = (scale.min(1) > .00012) & ((unit[:,1:]*unit[:,:-1]).sum(2).min(1) > .6)
        if softness:
            # Radius of curvature remains comparable across resolutions.
            turn_rate = np.linalg.norm(unit[:,1:]-unit[:,:-1],axis=2)
            curvature = 2*radius*turn_rate/(scale[:,1:]+scale[:,:-1])
            ok &= curvature.max(1) < 8./softness
        return ok

    if softness and part_depth > 0.:
        # Preserve the junction while diffusing the ends. If a tight turn
        # fails the curvature limit, retry it with the original smoothing.
        pin = 1-.65*part_depth*np.exp(-((t[:,1:-1]-pivot)/.14)**2)
        original = path.copy()
        relax(path, .25*softness*pin[...,None])
        ok = valid_path(path)
        retry = np.flatnonzero(~ok)
        if len(retry):
            free = original[retry]
            relax(free, .25*softness)
            path[retry] = free
            ok[retry] = valid_path(free)
    else:
        if softness:
            relax(path, .25*softness)
        ok = valid_path(path)
    if blocked is not None:
        ok &= ~blocked(path)
    dest,take = dest[:ok.sum()],take[ok]
    crown["positions"][dest] = path[ok]
    crown["width"][dest] = (.18+.75*np.sin(np.pi*t)**.65)*rng.uniform(.82,1.08,(len(dest),1))
    if softness:
        crown["width"][dest] *= 1-softness*(.32+.58*(2*t-1)**4)
    crown["tone"][dest] = (.67+.25*t)*rng.uniform(.8,1.14,(len(dest),1))
    sup = crown["support"]
    crown["local"][dest] = (path[ok]-sup[0]) @ frame(sup).T
    return dest,take
