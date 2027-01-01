"""Geodesic crown-root splicing for smooth hairline continuity.

Replaces a fraction of dome meridians with fibres that continue real root
tangents backwards in ellipsoid space, tucking blocked meridians first and
preserving deterministic RNG call order.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

__all__ = ["splice_roots"]


def _select_splice_candidates(
    points: np.ndarray,
    origin: np.ndarray,
    axes: np.ndarray,
    steps: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Identify valid hairline roots pointing along the upper dome shell."""
    a = (points[:, 0] - origin) / axes
    b = (points[:, max(1, steps // 9)] - origin) / axes
    depth = np.linalg.norm(a, axis=1)
    n = a / np.maximum(depth[:, None], 1.0e-8)
    tangent = a - b
    tangent -= n * (n * tangent).sum(1, keepdims=True)
    length = np.linalg.norm(tangent, axis=1)
    tangent /= np.maximum(length[:, None], 1.0e-8)
    valid = (
        (depth > 0.91)
        & (depth < 1.14)
        & (n[:, 2] > 0.48)
        & (n[:, 1] < 0.31)
        & (length > 0.026)
        & (tangent[:, 2] > -0.28)
    )
    return n, depth, tangent, np.flatnonzero(valid)


def _tuck_blocked_meridians(
    crown: dict[str, Any],
    origin: np.ndarray,
    axes: np.ndarray,
    radius: float,
    blocked: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    """Tuck meridians intersecting an accessory into an adjacent shell; return unresolved indices."""
    from .crown import frame

    # Removing a complete run of neighbouring meridians would punch
    # a horizontal slit under the band. Tuck those fibres into an
    # adjacent shell first; only give up the unresolved ones.
    meridians = crown["positions"]
    hit = np.flatnonzero(blocked(meridians))
    sup = crown["support"]
    basis_t = frame(sup).T
    for offset in (-0.021, 0.021, -0.042, 0.042, -0.064, 0.064, -0.088):
        if not len(hit):
            break
        q = meridians[hit]
        normal = (q - origin) / axes**2
        normal /= np.maximum(np.linalg.norm(normal, axis=2, keepdims=True), 1.0e-8)
        trial = q + radius * offset * normal
        bad = blocked(trial)
        keep = hit[~bad]
        meridians[keep] = trial[~bad]
        crown["local"][keep] = (trial[~bad] - sup[0]) @ basis_t
        hit = hit[bad]
    return hit


def _build_geodesic_splice_paths(
    points: np.ndarray,
    origin: np.ndarray,
    axes: np.ndarray,
    take: np.ndarray,
    n: np.ndarray,
    depth: np.ndarray,
    tangent: np.ndarray,
    t: np.ndarray,
    rng: np.random.Generator,
    softness: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Build geodesic splice paths blended onto traced locks while preserving RNG order."""
    amount = len(take)
    normal, direction = n[take], tangent[take]
    sideways = np.cross(normal, direction)
    pivot = rng.uniform(0.49, 0.67, (amount, 1))
    u = (pivot - t) / pivot
    angle = u * rng.uniform(0.54, 0.97, (amount, 1))
    # Backtracking a swept bang in a straight line crosses the parting.
    # Follow the root tangent only locally, then turn onto the crown flow.
    meridian = np.array([0.0, 1.0, 0.0]) - normal * normal[:, 1:2]
    meridian /= np.maximum(np.linalg.norm(meridian, axis=1, keepdims=True), 1.0e-8)
    turn = 0.095 * np.tanh(np.maximum(angle, 0.0) / 0.095)
    arc_step = np.minimum(angle, 0.0) + turn
    walk = arc_step[..., None] * direction[:, None] + (angle - arc_step)[..., None] * meridian[:, None]
    alignment = (direction * meridian).sum(1)[:, None]
    if softness:
        # Match the orientation of a root already pointing backwards.
        # A long, progressive turn avoids hooks at transverse partings.
        orient = np.where(alignment < -0.25, -1.0, 1.0)
        along = np.minimum(angle, 0.0) + 0.32 * np.tanh(np.maximum(angle, 0.0) / 0.32)
        sweep = direction[:, None] * along[..., None]
        sweep += meridian[:, None] * ((angle - along) * orient)[..., None]
        walk += softness * (sweep - walk)
    theta = np.linalg.norm(walk, axis=2, keepdims=True)
    geodesic = np.cos(theta) * normal[:, None] + np.sinc(theta / np.pi) * walk
    # Smoothly reconcile unequal depths across overlapped strips.
    lift = rng.uniform(-0.006, 0.006, (amount, 1))
    h = (
        0.981
        + lift
        + (depth[take, None] - 0.994) * np.exp(-15 * u * u)
        - 0.058 * np.maximum(u, 0.0) ** 3
        - 0.095 * np.minimum(u, 0.0) ** 2
    )
    splay = rng.normal(0.0, 0.011, (amount, 1)) * np.sin(np.pi * t)
    if softness:
        # Sink oblique crossings below the shell before they emerge above another panel.
        oblique = (1 - np.abs(alignment)) * np.clip(u * 4.0, 0.0, 1.0)
        h += softness * (
            0.013 * np.exp(-24 * u * u) - 0.052 * oblique - 0.008 * np.minimum(1.0, np.abs(u) * 4.0)
        )
        splay *= 1 - 0.72 * softness
    arc = geodesic * h[..., None] + sideways[:, None] * splay[..., None]
    path = _blend_with_lock_paths(arc, points[take], origin, axes, t, pivot, angle)
    return path, pivot


def _blend_with_lock_paths(
    arc: np.ndarray,
    selected_points: np.ndarray,
    origin: np.ndarray,
    axes: np.ndarray,
    t: np.ndarray,
    pivot: np.ndarray,
    angle: np.ndarray,
) -> np.ndarray:
    """Blend forward arc ends onto actual lock paths using arc-length matching."""
    amount, steps = arc.shape[:2]
    q = (selected_points - origin) / axes
    distance = np.cumsum(np.linalg.norm(np.diff(q, axis=1), axis=2), axis=1)
    distance = np.column_stack([np.zeros(amount), distance])
    after = np.clip((t - pivot) / (1 - pivot), 0.0, 1.0)
    requested = np.minimum(distance[:, -1:], np.maximum(-angle, 0.0))
    # Interpolate segments using per-path offsets for a single search.
    gap = distance[:, -1].max() + 1.0
    start = np.arange(amount)[:, None] * gap
    i = np.searchsorted((distance + start).ravel(), requested + start, side="right") - 1
    i = np.clip(i - np.arange(amount)[:, None] * steps, 0, steps - 2)
    rows = np.arange(amount)[:, None]
    f = (requested - distance[rows, i]) / np.maximum(distance[rows, i + 1] - distance[rows, i], 1.0e-8)
    strand = q[rows, i] + f[..., None] * (q[rows, i + 1] - q[rows, i])
    follow = 0.88 * after**2 * (3 - 2 * after)
    return (arc * (1 - follow[..., None]) + strand * follow[..., None]) * axes + origin


def _relax_path(p: np.ndarray, step: float | np.ndarray) -> None:
    """Apply 6 passes of interior Laplacian relaxation in place."""
    for _ in range(6):
        p[:, 1:-1] += step * (p[:, 2:] + p[:, :-2] - 2 * p[:, 1:-1])


def _valid_splice_path(p: np.ndarray, radius: float, softness: float) -> np.ndarray:
    """Return boolean mask of splice paths meeting segment, turn, and curvature bounds."""
    d = np.diff(p, axis=1)
    scale = np.linalg.norm(d, axis=2)
    unit = d / np.maximum(scale[..., None], 1.0e-10)
    ok = (scale.min(1) > 0.00012) & ((unit[:, 1:] * unit[:, :-1]).sum(2).min(1) > 0.6)
    if softness:
        # Radius of curvature remains comparable across resolutions.
        turn_rate = np.linalg.norm(unit[:, 1:] - unit[:, :-1], axis=2)
        curvature = 2 * radius * turn_rate / (scale[:, 1:] + scale[:, :-1])
        ok &= curvature.max(1) < 8.0 / softness
    return ok


def _smooth_and_validate_splices(
    path: np.ndarray,
    t: np.ndarray,
    pivot: np.ndarray,
    radius: float,
    blocked: Callable[[np.ndarray], np.ndarray] | None,
    softness: float,
    part_depth: float,
) -> np.ndarray:
    """Smooth candidate splice paths and validate geometry and accessory clearance."""
    for _ in range(3):
        path[:, 1:-1] = 0.25 * (path[:, :-2] + 2 * path[:, 1:-1] + path[:, 2:])
    if softness and part_depth > 0.0:
        # Preserve the junction while diffusing the ends. If a tight turn
        # fails the curvature limit, retry it with the original smoothing.
        pin = 1 - 0.65 * part_depth * np.exp(-(((t[:, 1:-1] - pivot) / 0.14) ** 2))
        original = path.copy()
        _relax_path(path, 0.25 * softness * pin[..., None])
        ok = _valid_splice_path(path, radius, softness)
        retry = np.flatnonzero(~ok)
        if len(retry):
            free = original[retry]
            _relax_path(free, 0.25 * softness)
            path[retry] = free
            ok[retry] = _valid_splice_path(free, radius, softness)
    else:
        if softness:
            _relax_path(path, 0.25 * softness)
        ok = _valid_splice_path(path, radius, softness)
    if blocked is not None:
        ok &= ~blocked(path)
    return ok


def splice_roots(
    crown: dict[str, Any],
    points: np.ndarray,
    radius: float,
    strength: float,
    seed: int,
    blocked: Callable[[np.ndarray], np.ndarray] | None = None,
    softness: float = 0.0,
    part_depth: float = 0.0,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Replace a share of meridians with fibres that continue real root tangents.

    Sweep backwards from the hairline in ellipsoid coordinates. Blend down
    onto the first portion of each traced lock and bury both ends. Return
    the source ids for the transition colour, without changing main roots.
    """
    from .crown import frame

    rng = np.random.default_rng(seed)
    count, steps = crown["width"].shape
    amount = round(count * 0.34 * strength)
    if not amount:
        return None
    origin = np.array([0.0, 0.0, 0.30 * radius])
    axes = crown["radii"]
    n, depth, tangent, candidates = _select_splice_candidates(points, origin, axes, steps)
    if not len(candidates):
        return None
    take = rng.choice(candidates, size=amount, replace=True)
    # Prefer to replace existing dome fibres crossing an accessory. Keep
    # the old meridian if the proposed continuation would also intersect.
    priority = rng.random(count)
    if blocked is not None:
        priority[_tuck_blocked_meridians(crown, origin, axes, radius, blocked)] += 1.0
    dest = np.argsort(-priority)[:amount]
    t = np.linspace(0.0, 1.0, steps)[None, :]
    path, pivot = _build_geodesic_splice_paths(
        points, origin, axes, take, n, depth, tangent, t, rng, softness
    )
    ok = _smooth_and_validate_splices(path, t, pivot, radius, blocked, softness, part_depth)
    dest, take = dest[: ok.sum()], take[ok]
    crown["positions"][dest] = path[ok]
    crown["width"][dest] = (0.18 + 0.75 * np.sin(np.pi * t) ** 0.65) * rng.uniform(0.82, 1.08, (len(dest), 1))
    if softness:
        crown["width"][dest] *= 1 - softness * (0.32 + 0.58 * (2 * t - 1) ** 4)
    crown["tone"][dest] = (0.67 + 0.25 * t) * rng.uniform(0.8, 1.14, (len(dest), 1))
    sup = crown["support"]
    crown["local"][dest] = (path[ok] - sup[0]) @ frame(sup).T
    return dest, take
