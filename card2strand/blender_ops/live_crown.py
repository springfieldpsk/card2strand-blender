"""Bind-time crown clearance helpers for rigid shifts and radial expansion."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import bpy
import numpy as np

from ..core.crown import frame


def _any_blocked(
    active: Sequence[Any], q: np.ndarray, widths: np.ndarray, margin: float
) -> np.ndarray:
    hit = np.zeros(len(q), bool)
    for collider in active:
        if hit.any():
            remaining = np.flatnonzero(~hit)
            if not len(remaining):
                break
            hit[remaining] = collider.grazing(q[remaining], widths[remaining], margin=margin)
        else:
            hit = collider.grazing(q, widths, margin=margin)
    return hit


def _find_rigid_crown_shift(
    p: np.ndarray,
    radii: np.ndarray,
    rows: np.ndarray,
    hits: Sequence[np.ndarray],
    active: Sequence[Any],
    radius: float,
    margin: float,
) -> tuple[np.ndarray, np.ndarray]:
    # Directions stay fixed because every trial starts at the original path.
    directions: list[np.ndarray] = []
    for collider, hit in zip(active, hits):
        if hit.any():
            direction = np.zeros((len(rows), 3))
            direction[hit[rows]] = collider.nearest_escape(p[hit], radii[hit], margin=margin)
            directions.append(direction)
    mid = p[rows, p.shape[1] // 2] - [0.0, 0.0, 0.30 * radius]
    directions.append(mid / np.maximum(np.linalg.norm(mid, axis=1, keepdims=True), 1.0e-12))
    axes = ((0, 0, 1), (0, -1, 0), (0, 1, 0), (1, 0, 0), (-1, 0, 0), (0, 0, -1))
    directions.extend(np.broadcast_to(axis, mid.shape) for axis in axes)
    shift = np.zeros((len(p), 3))
    pending = np.arange(len(rows))
    for step in (0.003, 0.006, 0.011, 0.018, 0.028, 0.042):
        for direction in directions:
            if not len(pending):
                break
            trial = direction[pending]
            use = trial.any(1)
            indices = rows[pending[use]]
            if not len(indices):
                continue
            delta = step * radius * trial[use]
            safe = ~_any_blocked(active, p[indices] + delta[:, None], radii[indices], margin)
            shift[indices[safe]] = delta[safe]
            cleared = np.zeros(len(pending), bool)
            cleared[use] = safe
            pending = pending[~cleared]
        if not len(pending):
            break
    return shift, pending


def _expand_radial_crown_shift(
    p: np.ndarray,
    radii: np.ndarray,
    indices: np.ndarray,
    active: Sequence[Any],
    radius: float,
    margin: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Expand from the original polished knots, retaining the first safe shell.
    radial = p[indices] - [0.0, 0.0, 0.30 * radius]
    radial /= np.maximum(np.linalg.norm(radial, axis=2, keepdims=True), 1.0e-12)
    knot_shift = np.zeros(p.shape)
    for step in (0.006, 0.012, 0.020, 0.032, 0.048, 0.070, 0.100):
        delta = step * radius * radial
        safe = ~_any_blocked(active, p[indices] + delta, radii[indices], margin)
        knot_shift[indices[safe]] = delta[safe]
        if safe.all():
            return knot_shift, indices[:0], radial[:0]
        indices, radial = indices[~safe], radial[~safe]
    return knot_shift, indices, radial


def _raycast_crown_lift(
    q: np.ndarray,
    widths: np.ndarray,
    radial: np.ndarray,
    active: Sequence[Any],
    radius: float,
    margin: float,
) -> np.ndarray:
    # Elongated occiputs (e.g. skull-in-Body avatars) can protrude well past a
    # uniform shell; lift only knots buried inside each collider.
    reach = 0.60 * radius
    need = np.zeros(q.shape[:2], np.float64)
    outer = q + reach * radial
    inward = -radial
    pad = widths + margin + 0.002
    for collider in active:
        lo, hi = collider.lo - pad[..., None], collider.hi + pad[..., None]
        seg_lo, seg_hi = np.minimum(q, outer), np.maximum(q, outer)
        ci, cj = np.nonzero(((seg_lo <= hi) & (seg_hi >= lo)).all(2))
        cast = collider.tree.ray_cast
        for a, b in zip(ci.tolist(), cj.tolist()):
            hit = cast(outer[a, b].tolist(), inward[a, b].tolist(), reach)[3]
            if hit is not None:
                depth = reach - hit + float(pad[a, b])
                if depth > need[a, b]:
                    need[a, b] = depth
    if not need.any():
        return np.zeros_like(q)
    for _ in range(4):
        blurred = need.copy()
        blurred[:, 1:-1] = 0.25 * (need[:, :-2] + 2.0 * need[:, 1:-1] + need[:, 2:])
        blurred[:, 0] = 0.5 * (need[:, 0] + need[:, 1])
        blurred[:, -1] = 0.5 * (need[:, -2] + need[:, -1])
        need = np.maximum(need, blurred)
    for _ in range(2):
        blurred = need.copy()
        blurred[:, 1:-1] = 0.25 * (need[:, :-2] + 2.0 * need[:, 1:-1] + need[:, 2:])
        need = blurred
    delta = need[..., None] * radial
    still = _any_blocked(active, q + delta, widths, margin)
    if still.any():
        bump = (need[still] > 0.0).astype(np.float64) * (0.015 * radius)
        delta[still] += bump[..., None] * radial[still]
    return delta


def _clear_crown(
    obj: bpy.types.Object,
    points: np.ndarray,
    trace: dict[str, Any],
    n: int,
    center: np.ndarray,
    rotation: np.ndarray,
    radius: float,
    obstacles: Sequence[Any],
) -> bool:
    """Try rigid shifts first, then expand stubborn arches along the skull."""
    p = (points[n:] - center) @ rotation
    radii = trace["strand_radii"][n:]
    margin = 0.00015
    active = [collider for collider in obstacles if collider]
    # grazing prunes whole curve boxes before doing segment or radius tests.
    hits = [c.grazing(p, radii, margin=margin) for c in active]
    rows = np.flatnonzero(np.logical_or.reduce(hits))
    if not len(rows):
        return False
    shift, pending = _find_rigid_crown_shift(p, radii, rows, hits, active, radius, margin)
    if len(pending):
        # A single translation can clear one temple and bury the other.
        knot_shift, remaining, radial = _expand_radial_crown_shift(
            p, radii, rows[pending], active, radius, margin
        )
        if len(remaining):
            knot_shift[remaining] = _raycast_crown_lift(
                p[remaining], radii[remaining], radial, active, radius, margin
            )
        knot_shift += shift[:, None]
        shift = knot_shift
    if not shift.any():
        return False
    local = trace["crown_coord"]
    offset = shift @ frame(trace["crown_support"]).T
    local[n:] += offset if offset.ndim == 3 else offset[:, None]
    obj.data.attributes["crown_coord"].data.foreach_set("vector", local.ravel())
    obj.data.update_tag()
    return True
