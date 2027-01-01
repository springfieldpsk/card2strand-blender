"""Bind-time face offset and shoulder draping solvers (no bpy dependency)."""
from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np

from ..core.guides import clear_surface, detour, drape_surface, limit_bends, restore_length


def _radius_samples(
    paths: np.ndarray, radii: np.ndarray, margin: float
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield knots and segment midpoints with their local clearance thresholds."""
    yield paths, radii + margin
    yield (
        0.5 * (paths[:, :-1] + paths[:, 1:]),
        0.5 * (radii[:, :-1] + radii[:, 1:]) + margin,
    )


def _face_contacts(
    face: Any,
    q: np.ndarray,
    clearance: np.ndarray,
    radius: float,
    step: float,
    crossing: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Measure signed depth along an outward normal, even on a thin shell."""
    nearest = q.copy()
    normal = face.surface_normals(q, nearest=nearest)
    radial = q - [0.0, 0.0, 0.25 * radius]
    radial /= np.maximum(np.linalg.norm(radial, axis=1, keepdims=True), 1.0e-12)
    outward = (normal * radial).sum(1) > 0.0
    direction = np.where(outward[:, None], normal, radial)
    needed = clearance - ((q - nearest) * direction).sum(1)

    # On the inner wall, the nearest point says nothing about the thickness
    # still to traverse. Measure the outer skin from outside the bounding box.
    back = np.flatnonzero(~outward)
    if len(back):
        reach = np.linalg.norm(face.hi - face.lo) + step
        origins = q[back] + reach * radial[back]
        cast = face.tree.ray_cast
        for row, origin, ray in zip(back, origins.tolist(), (-radial[back]).tolist()):
            distance = cast(origin, ray, reach)[3]
            if distance is not None:
                needed[row] = clearance[row] + reach - distance
            else:
                needed[row] = clearance[row] - np.linalg.norm(q[row] - nearest[row])

    # An off-centre hit may have a midpoint normal nearly parallel to the
    # segment. Slide both endpoints radially past it instead.
    if crossing is not None:
        missed = crossing & (needed < step)
        direction[missed] = radial[missed]
        needed[missed] = step
    return direction, needed


def _face_offset(
    face: Any,
    paths: np.ndarray,
    radii: np.ndarray,
    radius: float,
    gap: float,
) -> np.ndarray:
    """Spread the strongest local contact at each knot along its lock."""
    step = max(gap, 0.015 * radius)
    delta = np.zeros_like(paths)
    depth = np.zeros(paths.shape[:2])
    for mid, (samples, limits) in enumerate(_radius_samples(paths, radii, gap)):
        pad = limits[..., None]
        near = ((samples >= face.lo - pad) & (samples <= face.hi + pad)).all(2)
        if mid:
            # A thin surface can fall between all three samples. Test the
            # complete segment and give both endpoints a minimum escape step.
            a, b = paths[:, :-1], paths[:, 1:]
            i, j = np.nonzero(((np.minimum(a, b) <= face.hi) &
                               (np.maximum(a, b) >= face.lo)).all(2))
            crossing = np.zeros_like(near)
            crossing[i, j] = face.crossings(np.stack((a[i, j], b[i, j]), axis=1))
            near |= crossing
        else:
            near[:, 0] = False
        i, j = np.nonzero(near)
        if not len(i):
            continue
        direction, needed = _face_contacts(
            face, samples[i, j], limits[i, j], radius, step, crossing[i, j] if mid else None
        )
        for k in (j, j + 1) if mid else (j,):
            use = needed > depth[i, k]
            depth[i[use], k[use]] = needed[use]
            delta[i[use], k[use]] = needed[use, None] * direction[use]

    lock = np.clip(np.arange(paths.shape[1]) / 3.0, 0.0, 1.0)
    delta[:, 0] = 0.0
    for _ in range(3):
        delta[:, 1:-1] = 0.25 * (delta[:, :-2] + 2 * delta[:, 1:-1] + delta[:, 2:])
    return delta * lock[None, :, None]


def _clear_face(
    result: np.ndarray,
    radii: np.ndarray,
    radius: float,
    gap: float,
    face: Any,
    idx: np.ndarray,
) -> None:
    """Retry only unresolved strands, keeping the original arc and bind root."""
    original = result[idx]
    for _ in range(6):
        paths = result[idx]
        pushed = paths + _face_offset(face, paths, radii[idx], radius, gap)
        candidate = restore_length(original, pushed)
        if paths.shape[1] > 2:
            candidate = limit_bends(original, candidate)
        candidate[:, 0] = original[:, 0]
        result[idx] = candidate
        still = face.crossings(result[idx])
        if not still.any():
            break
        idx, original = idx[still], original[still]


def avoid(
    points: np.ndarray,
    radii: np.ndarray,
    radius: float,
    gap: float,
    face: Any,
    clothing: Any,
    height: float,
    *,
    shoulder_drape: float = 0.0,
) -> np.ndarray:
    result = points.copy()

    def solve(mask: np.ndarray, envelope: Any, side: int, ceiling: float = np.inf) -> None:
        if not mask.any():
            return
        paths = result[mask]
        lookup = envelope.sample(paths, side, radius, ceiling)
        if lookup is not None:
            if np.isfinite(ceiling):
                steered = detour(paths, lookup, side, gap, radius, ceiling)
                if shoulder_drape > 0.0:
                    clear = drape_surface(
                        steered, radii[mask], lookup, envelope.surface_normals,
                        side, gap, radius, strength=shoulder_drape, masked_normals=True,
                    )
                else:
                    clear = clear_surface(steered, radii[mask], lookup, side, gap, radius)
                paths = restore_length(paths, clear)
                # Trimming can move knots across the panel boundary. Recheck
                # interior samples on the new segments before storing offsets.
            result[mask] = clear_surface(paths, radii[mask], lookup, side, gap, radius)

    if face:
        # Only the facial side. Do not project the nape through the skull.
        front = (points[:, :, 1].mean(1) < -0.25 * radius) & (points[:, -1, 1] < 0.0)
        solve(front, face, -1)
        residual = face.crossings(result)
        if residual.any():
            _clear_face(result, radii, radius, gap, face, np.flatnonzero(residual))
    if clothing:
        # Keep a lock on the same side along its entire length. Exclude the
        # headdress by height, even when it shares a mesh with a costume.
        low = points[..., 2].min(1) < height
        front = points[:, -max(2, points.shape[1] // 5):, 1].mean(1) < 0
        for mask, sign in ((front, -1), (~front, 1)):
            solve(low & mask, clothing, sign, height)
    return result
