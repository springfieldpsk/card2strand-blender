"""Geometry-only filtering and sampling budgets, in a Z-up, -Y forward head frame."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .color_sampling import bilinear_sample_image
from .islands import CardMesh
from .isoline import NoOpenPaths, trace_isolines

BACK, FRONT, SIDE, ACCENT, CROWN = range(5)
REGIONS = ("back", "bangs", "sides", "accent", "crown")


@dataclass
class Layout:
    radius: float
    full_head: bool
    main: list[CardMesh]
    cap: list[CardMesh]
    regions: dict[int, int]
    excluded: dict[int, str]
    underlay: set[int]
    lower_back: set[int] = field(default_factory=set)


def estimate_origin(points: np.ndarray, face_points: np.ndarray | None = None) -> np.ndarray | None:
    """Estimate from upper hair, using face bounds only if the depth falls outside."""
    p = np.asarray(points, float)
    lo, hi = np.percentile(p, [1, 99.5], axis=0)
    upper = p[p[:, 2] >= hi[2] - 0.32 * (hi[2] - lo[2])]
    if len(upper) < 16:
        return None
    left, right = np.percentile(upper[:, 0], [2, 98])
    radius = (right - left) * 0.55
    if radius < 1e-6 or np.ptp(upper[:, 1]) < radius:
        return None
    origin = np.array(
        [0.5 * (left + right), np.percentile(upper[:, 1], 3) + 0.88 * radius, hi[2] - 1.35 * radius]
    )
    if face_points is not None and len(face_points) >= 8:
        face = np.asarray(face_points, float)
        f_lo, f_hi = face.min(0), face.max(0)
        if origin[1] > f_hi[1] or origin[1] < f_lo[1]:
            # Swept-back hair may leave the entire forehead exposed.
            width, depth, height = f_hi - f_lo
            half_width = 0.5 * width
            origin[1] = np.clip(f_lo[1] + 0.88 * half_width, f_lo[1] + 0.25 * depth, f_hi[1])
            origin[2] = np.clip(origin[2], f_lo[2] + 0.35 * height, f_hi[2] - 0.15 * height)
    return origin


def _near_vertices(a: np.ndarray, b: np.ndarray, distance: float) -> bool:
    """Test strict ``||a_i - b_j|| < distance`` proximity with AABB pruning.

    Uses a single vectorized distance matrix when ``len(a) * len(b) <= 65536``
    and iterates over bounded ``256 x 256`` NumPy blocks otherwise.
    """
    if distance <= 0.0 or len(a) == 0 or len(b) == 0:
        return False

    a_min, a_max = a.min(axis=0), a.max(axis=0)
    b_min, b_max = b.min(axis=0), b.max(axis=0)
    # Symmetric AABB early exit before allocating per-vertex masks.
    if np.any(a_max <= b_min - distance) or np.any(a_min >= b_max + distance):
        return False

    a_pruned = a[((a > b_min - distance) & (a < b_max + distance)).all(axis=1)]
    if len(a_pruned) == 0:
        return False

    pa_min, pa_max = a_pruned.min(axis=0), a_pruned.max(axis=0)
    b_pruned = b[((b > pa_min - distance) & (b < pa_max + distance)).all(axis=1)]
    if len(b_pruned) == 0:
        return False

    dist_sq = distance * distance
    na, nb = len(a_pruned), len(b_pruned)
    if na * nb <= 65536:
        delta = a_pruned[:, None, :] - b_pruned[None, :, :]
        return bool((np.sum(delta * delta, axis=2) < dist_sq).any())

    # Bounded-memory block fallback for large pruned vertex sets.
    block = 256
    for i in range(0, na, block):
        a_blk = a_pruned[i : i + block]
        for j in range(0, nb, block):
            delta = a_blk[:, None, :] - b_pruned[None, j : j + block, :]
            if (np.sum(delta * delta, axis=2) < dist_sq).any():
                return True
    return False


def _hanging_back_ids(
    cards: list[CardMesh],
    main: list[CardMesh],
    regions: dict[int, int],
    excluded: dict[int, str],
    r: float,
) -> set[int]:
    """Find low chains attached to rear locks that extend the groom's reach."""
    main_lo_z = min(float(c.vertices[:, 2].min()) / r for c in main)
    points: dict[int, np.ndarray] = {}
    bands: dict[int, np.ndarray] = {}
    deep: set[int] = set()
    for c in cards:
        key = c.island_id
        if excluded.get(key) != "low" or len(c.faces) < 8:
            continue
        p = c.vertices / r
        lo, hi = p.min(0), p.max(0)
        height = hi[2] - lo[2]
        if (height < 0.45 and c.length_m < 0.50 * r) or hi[1] <= 0.35 or lo[2] >= -1.20:
            continue
        root = p[p[:, 2] >= hi[2] - 0.15 * height].mean(0)
        if np.linalg.norm(root[:2]) < 0.55:
            continue
        points[key] = p
        bands[key] = p[p[:, 2] >= hi[2] - 0.25 * height]
        if float(c.vertices[:, 2].min()) / r < main_lo_z - 0.65:
            deep.add(key)
    if not deep:
        return set()

    seeds = {c.island_id: c.vertices / r for c in main if regions[c.island_id] == BACK}
    points.update(seeds)
    tops = {key: p[:, 2].max() for key, p in points.items()}

    def flood(starts: Any, candidates: set[int], *, downward: bool) -> set[int]:
        queue = deque(starts)
        remaining = candidates - set(starts)
        while queue and remaining:
            active = queue.popleft()
            for key in remaining.copy():
                if downward and tops[key] > tops[active] + 0.15:
                    continue
                target = bands[key] if downward else points[key]
                if _near_vertices(points[active], target, 0.38):
                    remaining.remove(key)
                    queue.append(key)
        return candidates - remaining

    attached = flood(seeds, set(bands), downward=True)
    # Flood back from deep tips using only attached cards. Scalp locks must
    # not bridge otherwise separate components on opposite sides of the neck.
    return flood(attached & deep, attached, downward=False)


def head_layout(
    cards: list[CardMesh],
    *,
    radius: float = 0.0,
    smart: bool = True,
    clean_shells: bool = True,
    low_cut: float = 0.12,
    partition_cap: bool = True,
) -> Layout:
    """Separate the upper shell from open locks, preserving partial grooms.

    Input cards are in metres relative to the head origin. Detection needs
    evidence of both a roof and surrounding hair. Winding is inferred from
    the upper shell and is never a reason to reject a single isolated card.
    """
    if not cards:
        raise ValueError("No cards to classify.")
    cloud = np.vstack([c.vertices for c in cards])
    top = float(np.percentile(cloud[:, 2], 99.5))
    r = radius or max(top / 1.36, 1e-5)
    normalized = cloud / r
    xy = np.linalg.norm(normalized[:, :2], axis=1)
    roof = (normalized[:, 2] > 0.73) & (xy < 0.72)
    shell = (normalized[:, 2] > 0.12) & (xy > 0.48) & (xy < 1.43)
    azimuth = np.arctan2(normalized[shell, 1], normalized[shell, 0])
    occupied = np.unique(np.floor((azimuth + np.pi) * (6 / np.pi)).astype(int) % 12)
    full = bool(roof.sum() >= 3 and len(occupied) >= 8)
    main: list[CardMesh] = []
    cap: list[CardMesh] = []
    regions: dict[int, int] = {}
    excluded: dict[int, str] = {}
    underlay: set[int] = set()
    lower_back: set[int] = set()
    min_frag, flat_z, flat_xy = 0.40, 0.25, 0.85
    if full and smart:
        # Adapt to short cuts without letting tiny debris set the length scale.
        lens = [c.length_m / r for c in cards if c.length_m >= 0.10 * r]
        med_len = float(np.median(lens)) if lens else 2.0
        if med_len < 1.15:
            min_frag = max(0.18, min(0.40, 0.35 * med_len))
            flat_z = max(0.12, min(0.25, 0.22 * med_len))
            flat_xy = max(0.45, min(0.85, 0.74 * med_len))
    # Signed radial facing is meaningful for a dome but ambiguous on a falling tail.
    high = [c.out_dot for c in cards if c.vertices[:, 2].max() > 0.65 * r and abs(c.out_dot) > 0.25]
    sign = -1 if high and np.median(high) < 0 else 1
    for c in cards:
        p = c.vertices / r
        lo, hi = p.min(0), p.max(0)
        span = hi - lo
        face = sign * c.out_dot
        if full and smart:
            reason = None
            root = p[p[:, 2] >= hi[2] - 0.12 * span[2]].mean(0)
            # Some long inner curtains originate at the nape, below the
            # principal scalp. Preserve their coverage without giving them
            # the full area-based budget of a long exterior lock.
            # The root must be near the *exterior* of the neck. A panel
            # rooted inside the neck tends to re-emerge through a collar.
            # Winding alone cannot distinguish those from a real seam filler.
            backing = (
                hi[2] < low_cut
                and hi[2] > -0.65
                and span[2] > 1.25
                and 0.80 < np.linalg.norm(root[:2]) < 1.25
                and root[1] > 0.45
                and hi[1] > 1.1
            )
            if backing:
                underlay.add(c.island_id)
            elif hi[2] < low_cut:
                # Long exterior layers share the normal back density budget.
                exterior_lower = (
                    hi[2] > -1.05
                    and span[2] > 1.20
                    and 0.70 < np.linalg.norm(root[:2]) < 1.45
                    and root[1] > 0.25
                    and hi[1] > 0.65
                    and face > 0.25
                )
                if exterior_lower:
                    lower_back.add(c.island_id)
                    main.append(c)
                    regions[c.island_id] = BACK
                    continue
                reason = "low"
            elif c.length_m < min_frag * r or (span[2] < flat_z and max(span[:2]) < flat_xy):
                reason = "fragment"
            elif clean_shells and face < -0.045:
                reason = "inward"
            if reason:
                excluded[c.island_id] = reason
                continue
        # Broad skull panels wrap over the head or across the temples.
        # Short, narrow forehead locks remain in the main pass.
        compact = lo[2] > -0.76 and np.max(np.linalg.norm(p[:, :2], axis=1)) < 1.55
        wraps = (span[1] > 0.90 and hi[1] > 0.28 and hi[2] > 0.55) or (
            span[0] > 1.50 and lo[2] > 0.05
        )
        nape = lo[1] > 0.12 and hi[1] > 0.84 and face > 0.70
        if full and partition_cap and compact and ((wraps and face > 0.48) or nape):
            cap.append(c)
            continue
        tip = p[p[:, 2] <= lo[2] + 0.18 * span[2]].mean(0)
        if c.island_id in underlay:
            region = BACK
        elif tip[1] < -0.34 and abs(tip[0]) < 0.85 and tip[2] > -0.78:
            region = FRONT
        elif tip[1] < -0.28 or (abs(tip[0]) > 0.60 and tip[1] < 0.12):
            region = SIDE
        else:
            region = BACK
        main.append(c)
        regions[c.island_id] = region
    if full and smart and main and "low" in excluded.values():
        hanging = _hanging_back_ids(cards, main, regions, excluded, r)
        for c in cards:
            if c.island_id in hanging:
                del excluded[c.island_id]
                main.append(c)
                regions[c.island_id] = BACK
                lower_back.add(c.island_id)
    if not main:
        # A cap alone or an unrecognised partial input can still be traced normally.
        main = list(cards)
        regions = {c.island_id: BACK for c in main}
        cap, excluded, full = [], {}, False
    return Layout(float(r), full, main, cap, regions, excluded, underlay, lower_back)


def allocate(total: int, weights: Any, available: Any) -> np.ndarray:
    """Largest-remainder apportionment. Empty regions donate their budget."""
    w = np.asarray(weights, float)
    allowed = np.asarray(available, bool)
    if w.shape != allowed.shape or not np.isfinite(w).all() or np.any(w < 0):
        raise ValueError("Invalid region weights.")
    w = w * allowed
    if not np.any(w):
        raise ValueError("Give at least one available hair region a positive weight.")
    ideal = w * (total / w.sum())
    result = np.floor(ideal).astype(int)
    order = np.argsort(result - ideal, kind="stable")
    result[order[: total - result.sum()]] += 1
    return result


def accent_masks(
    cards: list[CardMesh],
    texture: np.ndarray | dict[int, np.ndarray] | None,
    threshold: float,
) -> dict[int, np.ndarray]:
    """Measure chromaticity outliers, ignoring brightness and very dark texels."""
    if texture is None or not cards:
        return {}
    uv_arrays: list[np.ndarray] = []
    for c in cards:
        if c.uvs is None:
            return {}
        uv_arrays.append(c.uvs)
    if isinstance(texture, dict):
        if not texture:
            return {}
        fallback = texture.get(-1, next(iter(texture.values())))
        rgb = np.vstack(
            [
                bilinear_sample_image(texture.get(c.material_index, fallback), uvs[c.faces].mean(1))
                for c, uvs in zip(cards, uv_arrays)
            ]
        )
    else:
        rgb = bilinear_sample_image(
            texture,
            np.vstack([uvs[c.faces].mean(1) for c, uvs in zip(cards, uv_arrays)]),
        )
    brightness = rgb.sum(1)
    valid = brightness > 0.045
    if not valid.any():
        return {}
    chroma = rgb / np.maximum(brightness[:, None], 1e-6)
    distance = np.linalg.norm(chroma - np.median(chroma[valid], axis=0), axis=1)
    mid = np.median(distance[valid])
    mad = np.median(np.abs(distance[valid] - mid))
    match = valid & (distance > max(threshold, mid + 5 * mad))
    if not match.any() or match.sum() > 0.25 * valid.sum():
        return {}
    result: dict[int, np.ndarray] = {}
    start = 0
    for c in cards:
        end = start + len(c.faces)
        if match[start:end].any():
            result[c.island_id] = match[start:end]
        start = end
    return result


def trace_regions(
    layout: Layout,
    texture: np.ndarray | dict[int, np.ndarray] | None,
    *,
    count: int,
    steps: int,
    seed: int,
    min_length: float,
    weights: Any,
    threshold: float = 0.13,
    axis: str = "AUTO",
    reverse: bool = False,
    smart: bool = True,
    root_filter: Any = None,
) -> dict[str, Any]:
    """Draw open paths within regions, retaining the same source indices and UVs."""
    main = layout.main
    options: dict[str, Any] = dict(
        steps=steps, min_length=min_length, axis=axis, reverse=reverse, root_filter=root_filter
    )
    if weights is None:
        trace = trace_isolines(main, np.zeros(3), count=count, seed=seed, **options)
        trace["regions"] = np.array([layout.regions[i] for i in trace["card_ids"]], np.int32)
        return trace
    masks = accent_masks(main, texture, threshold)
    groups = [[c for c in main if layout.regions[c.island_id] == i] for i in range(3)]
    groups.append([c for c in main if c.island_id in masks])
    available = [bool(g) for g in groups]
    chunks: list[dict[str, Any]] = []
    skipped: list[str] = []
    while True:
        budget = allocate(count, weights, available)
        chunks.clear()
        for i, n in enumerate(budget):
            if not n:
                continue
            group = groups[i]
            # Area alone lets the longest panels dominate. A partial length
            # correction allocates more paths to narrower secondary locks.
            face_weights = np.concatenate(
                [
                    masks[c.island_id].astype(float)
                    if i == ACCENT
                    else np.full(len(c.faces), 1 / max(0.001, c.length_m) ** 0.6)
                    for c in group
                ]
            )
            # Use a separate, bounded draw for nape panels so a large
            # underlay cannot displace the principal rear locks.
            if i == BACK and layout.underlay:
                upper = [c for c in group if c.island_id not in layout.underlay]
                lower = [c for c in group if c.island_id in layout.underlay]
                reserve = min(int(n * 0.24), int(n * len(lower) / (len(lower) + 2)))
                if upper and reserve:
                    try:
                        backing = trace_isolines(
                            lower,
                            np.zeros(3),
                            count=reserve,
                            seed=seed + 17,
                            guard_radius=layout.radius,
                            root_floor=-np.inf,
                            **options,
                        )
                    except NoOpenPaths:
                        pass
                    else:
                        backing["regions"] = np.full(reserve, BACK, np.int32)
                        chunks.append(backing)
                        n -= reserve
                    use = np.repeat(
                        [c.island_id not in layout.underlay for c in group],
                        [len(c.faces) for c in group],
                    )
                    face_weights = face_weights[use]
                    group = upper
            root_floor = -0.65 if i == BACK and layout.underlay else -0.05
            if i == BACK and layout.lower_back:
                for c in group:
                    if c.island_id in layout.lower_back:
                        root_floor = min(root_floor, c.vertices[:, 2].max() / layout.radius - 0.10)
            try:
                part = trace_isolines(
                    group,
                    np.zeros(3),
                    count=int(n),
                    seed=seed + 101 * i,
                    face_weights=face_weights,
                    guard_radius=layout.radius if smart and layout.full_head else 0.0,
                    root_floor=root_floor,
                    **options,
                )
            except NoOpenPaths:
                available[i] = False
                if not any(available):
                    raise
                skipped.append(REGIONS[i])
                break
            part["regions"] = np.full(n, i, np.int32)
            chunks.append(part)
        else:
            break
    result: dict[str, Any] = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0] if k != "axes"}
    result["axes"] = {
        key: sum(c["axes"].get(key, 0) for c in chunks)
        for key in sorted(set().union(*(c["axes"] for c in chunks)))
    }
    result["skipped"] = skipped
    return result
