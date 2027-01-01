"""Root-locked combing and one-sided clearance constraints, in head space."""
from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np


def _unit(a: np.ndarray) -> np.ndarray:
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1.e-10)


def resample(path: np.ndarray, steps: int) -> np.ndarray:
    distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    if distance[-1] < 1.e-7:
        raise ValueError("Guide has no length.")
    t = np.linspace(0., distance[-1], steps)
    return np.column_stack([np.interp(t, distance, a) for a in path.T])


def mean_guides(points: np.ndarray, bundles: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One path per lock, smoothing interior points only."""
    _, index, count = np.unique(bundles, return_inverse=True, return_counts=True)
    index = index.ravel()
    guides = np.zeros((len(count), *points.shape[1:]), float)
    np.add.at(guides, index, points)
    guides /= count[:, None, None]
    guides[:, 1:-1] = (guides[:, :-2] + 2*guides[:, 1:-1] + guides[:, 2:]) * .25
    return guides, index, count


def _match(points: np.ndarray, guides: np.ndarray, radius: float) -> tuple[np.ndarray, np.ndarray]:
    # A tip edit must not change which lock is attached. Use the root and
    # initial heading only. Limit memory even for dense user-drawn curves.
    indices = np.empty(len(points), np.int32)
    weights = np.empty(len(points), np.float32)
    k = max(1, points.shape[1] // 6)
    batch = max(1, 250000 // len(guides))
    for start in range(0, len(points), batch):
        sl = slice(start, start+batch)
        error = (
            .75 * np.sum((points[sl, None, 0] - guides[None, :, 0])**2, axis=2)
            + .25 * np.sum((points[sl, None, k] - guides[None, :, k])**2, axis=2)
        )
        indices[sl] = error.argmin(1)
        weights[sl] = np.maximum(0., 1 - error.min(1) / radius**2)**2
    return indices, weights


def comb(
    points: np.ndarray,
    bundles: np.ndarray,
    strength: float,
    guides: Sequence[np.ndarray] | np.ndarray | None = None,
    radius: float = .035,
) -> np.ndarray:
    """Blend unit tangents, then integrate each strand's own segment lengths."""
    if not strength:
        return points.copy()
    if guides is None:
        guides, index, _ = mean_guides(points, bundles)
        # Avoid pulling a diverging parting into the bundle on the opposite side.
        deviation = np.linalg.norm(points-guides[index], axis=2).max(1)
        length = np.linalg.norm(np.diff(points, axis=1), axis=2).sum(1)
        weights = 1 / (1 + (deviation / np.maximum(.10*length, 1.e-7))**2)
    else:
        if not len(guides) or radius <= 0:
            raise ValueError("Provide non-empty open guides and a positive influence radius.")
        guides = np.array([resample(path, points.shape[1]) for path in guides])
        index, weights = _match(points, guides, radius)
    delta = np.diff(points, axis=1)
    tangent = _unit(delta)
    target = _unit(np.diff(guides, axis=1))[index]
    agree = np.sum(tangent * target, axis=2)
    ramp = np.minimum(1., np.arange(1, points.shape[1]) / (points.shape[1]*.2))
    amount = (strength * weights[:, None] * ramp * np.clip(agree + .25, 0., 1.))[..., None]
    direction = _unit(tangent + amount * (target - tangent))
    result = points.copy()
    result[:, 1:] = points[:, :1] + np.cumsum(
        direction * np.linalg.norm(delta, axis=2, keepdims=True), axis=1
    )
    result[weights == 0] = points[weights == 0]
    return result


def detour(
    points: np.ndarray,
    surface: Callable[[np.ndarray], np.ndarray],
    sign: float,
    gap: float,
    radius: float,
    ceiling: float,
) -> np.ndarray:
    """Try lateral corridors when a raised panel would push tips far forward.
    Use a soft minimum so neighbouring strands can fan out continuously.
    """
    x, z = points[..., 0], points[..., 2]
    cost = np.maximum(0., surface(points)+gap-sign*points[..., 1]).max(1)
    move = (cost > .10*radius) & (np.abs(x[:, -1]) > .12*radius)
    if not move.any():
        return points
    paths = points[move].copy()
    side = np.sign(x[move, -1:])
    t = np.clip((ceiling-z[move]) / radius, 0., 1.)
    ramp = side*t*t*(3-2*t)
    ramp[:, 0] = 0.
    options = np.linspace(0., .72*radius, 13)
    score_rows: list[np.ndarray] = []
    for d in options:
        paths[..., 0] = x[move] + d*ramp
        deficit = np.maximum(0., surface(paths)+gap-sign*paths[..., 1])
        score_rows.append(deficit.max(1)**2 + .40*d*d)
    scores = np.array(score_rows)
    weights = np.exp((scores.min(0)-scores)/(.095*radius)**2)
    distance = np.average(np.broadcast_to(options[:, None], scores.shape), axis=0, weights=weights)
    gain = np.clip((cost[move]/radius-.10)/.22, 0., 1.)
    result = points.copy()
    result[move, :, 0] += ramp*(distance*gain)[:, None]
    return result


def restore_length(points: np.ndarray, solved: np.ndarray) -> np.ndarray:
    """Trim excess arc length after a detour while retaining the bind root."""
    length = np.linalg.norm(np.diff(points, axis=1), axis=2).sum(1)
    arc = np.linalg.norm(np.diff(solved, axis=1), axis=2).cumsum(1)
    stretched = arc[:, -1] > length*1.015
    for i in np.flatnonzero(stretched):
        t = np.linspace(0., length[i], points.shape[1])
        knots = np.r_[0., arc[i]]
        for axis in range(3):
            solved[i, :, axis] = np.interp(t, knots, solved[i, :, axis])
    return solved


def clear_surface(
    points: np.ndarray,
    radii: np.ndarray,
    surface: Callable[[np.ndarray], np.ndarray],
    sign: float,
    gap: float,
    radius: float,
) -> np.ndarray:
    """Solve front or back clearance along local Y. Constrain the interior
    of segments as well as knots, spreading the displacement along the lock.
    """
    needed = np.zeros(points.shape[:2], np.float32)
    for f in (0., .25, .5, .75):
        if f:
            q = points[:, :-1]*(1-f) + points[:, 1:]*f
            width = radii[:, :-1]*(1-f) + radii[:, 1:]*f
        else:
            q, width = points, radii
        deficit = surface(q) + gap + width - sign*q[..., 1]
        if f:
            np.maximum(needed[:, :-1], deficit, out=needed[:, :-1])
            np.maximum(needed[:, 1:], deficit, out=needed[:, 1:])
        else:
            np.maximum(needed, deficit, out=needed)
    hit = needed.max(1) > 0
    if not hit.any():
        return points
    p = points[hit]
    lower = np.minimum(needed[hit], radius * .85)
    lower[:, 0] = 0.
    u = lower.copy()
    # Projected relaxation for a taut offset profile, free at the tip.
    for _ in range(min(96, 2*points.shape[1])):
        u[:, 1:-1] = np.maximum(lower[:, 1:-1], .5*(u[:, :-2]+u[:, 2:]))
        u[:, -1] = np.maximum(lower[:, -1], u[:, -2]*.99)
    arc = np.cumsum(np.linalg.norm(np.diff(p, axis=1), axis=2), axis=1)
    u[:, 1:] *= np.minimum(1., arc / (.28*radius))**2
    result = points.copy()
    result[hit, :, 1] += sign*u
    return result


def _drape_deficit(
    points: np.ndarray,
    radii: np.ndarray,
    surface: Callable[[np.ndarray], np.ndarray],
    sign: float,
    gap: float,
) -> np.ndarray:
    """Project each quarter-segment constraint onto both incident knots."""
    needed = np.zeros(points.shape[:2], dtype=points.dtype)
    for f in (0., .25, .5, .75):
        if f:
            q = points[:, :-1]*(1-f) + points[:, 1:]*f
            width = radii[:, :-1]*(1-f) + radii[:, 1:]*f
        else:
            q, width = points, radii
        deficit = surface(q) + gap + width - sign*q[..., 1]
        if f:
            np.maximum(needed[:, :-1], deficit, out=needed[:, :-1])
            np.maximum(needed[:, 1:], deficit, out=needed[:, 1:])
        else:
            np.maximum(needed, deficit, out=needed)
    return needed


def drape_surface(
    points: np.ndarray,
    radii: np.ndarray,
    surface: Callable[[np.ndarray], np.ndarray],
    normal_lookup: Callable[..., np.ndarray],
    sign: float,
    gap: float,
    radius: float,
    strength: float = 1.0,
    *,
    masked_normals: bool = False,
) -> np.ndarray:
    """Lift penetrating locks over a garment, keeping their bind roots fixed."""
    if strength <= 0.:
        return points.copy()
    needed = _drape_deficit(points, radii, surface, sign, gap)
    hit = needed.max(1) > 0.
    if not hit.any():
        return points
    p = points[hit]
    needed = needed[hit]
    # Orient before filtering so opposite windings on a lining cannot cancel.
    iterations = min(96, 2*points.shape[1])
    if masked_normals and needed.size > 1024:
        # The lift diffuses in both directions with width sqrt(iterations).
        # Extending a contact normal all the way to the scalp can swing the
        # shoulder by centimetres. Keep the significant part of that stencil.
        reach = int(np.ceil(2.5 * np.sqrt(iterations)))
        j = np.arange(p.shape[1])
        counts = np.pad(np.cumsum(needed > 0., axis=1), ((0, 0), (1, 0)))
        active = counts[:, np.minimum(j+reach+1, len(j))] > counts[:, np.maximum(j-reach, 0)]
        normals = normal_lookup(p, mask=active)
    else:
        normals = normal_lookup(p)
    n = np.array(normals, dtype=p.dtype, copy=True)
    n[n[..., 1]*sign < 0.] *= -1.
    for _ in range(5):
        # Reflect the stencil at the ends so a single noisy end normal
        # cannot seed a lateral kick in the displacement filter.
        ends = .5*(n[:, [0, -1]] + n[:, [1, -2]])
        n[:, 1:-1] = .25*(n[:, :-2] + 2*n[:, 1:-1] + n[:, 2:])
        n[:, [0, -1]] = ends
        n = _unit(n)
    n[..., 2] = np.maximum(n[..., 2], -.15)
    # The axial share is at least .35, even for a tangent or missing normal.
    blend = .65*strength
    d = blend*n
    d[..., 1] += sign*(1.-blend)
    d = _unit(d)
    boost = np.minimum(1.35, 1./np.maximum(.55, np.abs(d[..., 1])))
    lower = np.minimum(needed*boost, radius*.85)
    lower[:, 0] = 0.

    # A full Y compensation alone would flare just as far as clear_surface
    # on a 45-degree slope. Probe the lateral/lift component at unchanged Y.
    # On a plane, scale by the fraction of predicted clearance actually
    # needed. Never shorten a push whose magnitude was capped too early.
    probe = p.copy()
    probe[..., ::2] += d[..., ::2]*lower[..., None]
    remaining = _drape_deficit(probe, radii[hit], surface, sign, gap)
    closing = lower*np.abs(d[..., 1]) + np.maximum(0., needed-remaining)
    lower *= np.divide(needed, closing, out=np.ones_like(needed), where=closing > needed)

    u = lower.copy()
    for _ in range(iterations):
        u[:, 1:-1] = np.maximum(lower[:, 1:-1], .5*(u[:, :-2]+u[:, 2:]))
        u[:, -1] = np.maximum(lower[:, -1], u[:, -2]*.99)
    arc = np.cumsum(np.linalg.norm(np.diff(p, axis=1), axis=2), axis=1)
    # Smooth the vector, including changes of direction over a sloped edge.
    delta = d*u[..., None]
    for _ in range(2):
        delta[:, 1:-1] = .25*(delta[:, :-2] + 2*delta[:, 1:-1] + delta[:, 2:])
    delta[:, -1] = .65*delta[:, -1] + .35*delta[:, -2]
    # Maintain the minimum lift along the filtered normal and the push cap.
    # Apply the root taper last so diffusion cannot flatten its quadratic rise.
    shortfall = np.maximum(0., lower - np.sum(delta*d, axis=2))
    delta += shortfall[..., None]*d
    cap = .85*radius
    delta *= (cap / np.maximum(cap, np.linalg.norm(delta, axis=2)))[..., None]
    delta[:, 1:] *= np.minimum(1., arc / (.28*radius))[:, :, None]**2
    result = points.copy()
    result[hit, 1:] += delta[:, 1:]
    return result


def limit_bends(base: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Back off individual corrections that create kinks or collapsed steps."""
    result = target.copy()
    old = np.linalg.norm(np.diff(base, axis=1), axis=2)
    rows = np.arange(len(base))
    for _ in range(6):
        seg = np.diff(result[rows], axis=1)
        tangent = _unit(seg)
        dot = np.sum(tangent[:, 1:] * tangent[:, :-1], axis=2)
        bad = (dot.min(1) < .22) | (np.linalg.norm(seg, axis=2) < .45*old[rows]).any(1)
        rows = rows[bad]
        if not len(rows):
            return result
        result[rows] = .5*(base[rows] + result[rows])
    result[rows] = base[rows]
    return result
