"""Geometry-only filtering and sampling budgets, in a Z-up, -Y forward head frame."""
from __future__ import annotations

from collections import deque
from collections.abc import Iterable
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


def _flood_hanging_back(
    starts: Iterable[int],
    candidates: set[int],
    points: dict[int, np.ndarray],
    bands: dict[int, np.ndarray],
    tops: dict[int, float],
    *,
    downward: bool,
) -> set[int]:
    """Flood through nearby candidate cards either downward from roots or upward from deep tips."""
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


def _collect_hanging_candidates(
    cards: list[CardMesh],
    excluded: dict[int, str],
    main_lo_z: float,
    r: float,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], set[int]]:
    """Collect low rear cards that could extend the groom's reach."""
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
    return points, bands, deep


def _hanging_back_ids(
    cards: list[CardMesh],
    main: list[CardMesh],
    regions: dict[int, int],
    excluded: dict[int, str],
    r: float,
) -> set[int]:
    """Find low chains attached to rear locks that extend the groom's reach."""
    main_lo_z = min(float(c.vertices[:, 2].min()) / r for c in main)
    points, bands, deep = _collect_hanging_candidates(cards, excluded, main_lo_z, r)
    if not deep:
        return set()

    seeds = {c.island_id: c.vertices / r for c in main if regions[c.island_id] == BACK}
    points.update(seeds)
    tops = {key: float(p[:, 2].max()) for key, p in points.items()}
    attached = _flood_hanging_back(seeds, set(bands), points, bands, tops, downward=True)
    # Flood back from deep tips using only attached cards. Scalp locks must
    # not bridge otherwise separate components on opposite sides of the neck.
    return _flood_hanging_back(attached & deep, attached, points, bands, tops, downward=False)


def _detect_full_head_and_winding(
    cards: list[CardMesh],
    cloud: np.ndarray,
    r: float,
) -> tuple[bool, int]:
    """Detect whether cards wrap a full head and infer outward radial winding sign."""
    normalized = cloud / r
    xy = np.linalg.norm(normalized[:, :2], axis=1)
    roof = (normalized[:, 2] > 0.73) & (xy < 0.72)
    shell = (normalized[:, 2] > 0.12) & (xy > 0.48) & (xy < 1.43)
    azimuth = np.arctan2(normalized[shell, 1], normalized[shell, 0])
    occupied = np.unique(np.floor((azimuth + np.pi) * (6 / np.pi)).astype(int) % 12)
    full = bool(roof.sum() >= 3 and len(occupied) >= 8)
    # Signed radial facing is meaningful for a dome but ambiguous on a falling tail.
    high = [c.out_dot for c in cards if c.vertices[:, 2].max() > 0.65 * r and abs(c.out_dot) > 0.25]
    sign = -1 if high and np.median(high) < 0 else 1
    return full, sign


def _fragment_thresholds(
    cards: list[CardMesh],
    r: float,
    full: bool,
    smart: bool,
) -> tuple[float, float, float]:
    """Compute fragment-rejection length/span thresholds scaled for short cuts."""
    min_frag, flat_z, flat_xy = 0.40, 0.25, 0.85
    if not (full and smart):
        return min_frag, flat_z, flat_xy
    # Adapt to short cuts without letting tiny debris set the length scale.
    lens = [c.length_m / r for c in cards if c.length_m >= 0.10 * r]
    med_len = float(np.median(lens)) if lens else 2.0
    if med_len < 1.15:
        min_frag = max(0.18, min(0.40, 0.35 * med_len))
        flat_z = max(0.12, min(0.25, 0.22 * med_len))
        flat_xy = max(0.45, min(0.85, 0.74 * med_len))
    return min_frag, flat_z, flat_xy


def _is_nape_backing(
    hi: np.ndarray,
    span: np.ndarray,
    root: np.ndarray,
    low_cut: float,
) -> bool:
    """Return True for long inner nape curtains rooted near the exterior of the neck."""
    # The root must be near the *exterior* of the neck. A panel rooted inside
    # the neck tends to re-emerge through a collar.
    return bool(
        hi[2] < low_cut
        and hi[2] > -0.65
        and span[2] > 1.25
        and 0.80 < np.linalg.norm(root[:2]) < 1.25
        and root[1] > 0.45
        and hi[1] > 1.1
    )


def _is_exterior_lower_back(
    hi: np.ndarray,
    span: np.ndarray,
    root: np.ndarray,
    face: float,
) -> bool:
    """Return True for long exterior lower-back layers sharing the normal back budget."""
    return bool(
        hi[2] > -1.05
        and span[2] > 1.20
        and 0.70 < np.linalg.norm(root[:2]) < 1.45
        and root[1] > 0.25
        and hi[1] > 0.65
        and face > 0.25
    )


def _smart_card_status(
    c: CardMesh,
    p: np.ndarray,
    hi: np.ndarray,
    span: np.ndarray,
    face: float,
    r: float,
    low_cut: float,
    clean_shells: bool,
    thresholds: tuple[float, float, float],
) -> str:
    """Classify a card under smart full-head filtering."""
    min_frag, flat_z, flat_xy = thresholds
    root = p[p[:, 2] >= hi[2] - 0.12 * span[2]].mean(0)
    if _is_nape_backing(hi, span, root, low_cut):
        return "underlay"
    if hi[2] < low_cut:
        return "lower_back" if _is_exterior_lower_back(hi, span, root, face) else "low"
    if c.length_m < min_frag * r or (span[2] < flat_z and max(span[:2]) < flat_xy):
        return "fragment"
    if clean_shells and face < -0.045:
        return "inward"
    return ""


def _is_cap_card(
    p: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    span: np.ndarray,
    face: float,
) -> bool:
    """Identify broad skull panels wrapping over the head or across the temples."""
    compact = bool(lo[2] > -0.76 and np.max(np.linalg.norm(p[:, :2], axis=1)) < 1.55)
    wraps = bool((span[1] > 0.90 and hi[1] > 0.28 and hi[2] > 0.55) or (span[0] > 1.50 and lo[2] > 0.05))
    nape = bool(lo[1] > 0.12 and hi[1] > 0.84 and face > 0.70)
    return compact and ((wraps and face > 0.48) or nape)


def _assign_card_region(
    p: np.ndarray,
    lo: np.ndarray,
    span: np.ndarray,
    is_underlay: bool,
) -> int:
    """Assign a kept main card to FRONT, SIDE, or BACK region based on tip position."""
    if is_underlay:
        return BACK
    tip = p[p[:, 2] <= lo[2] + 0.18 * span[2]].mean(0)
    if tip[1] < -0.34 and abs(tip[0]) < 0.85 and tip[2] > -0.78:
        return FRONT
    if tip[1] < -0.28 or (abs(tip[0]) > 0.60 and tip[1] < 0.12):
        return SIDE
    return BACK


def _classify_layout_cards(
    cards: list[CardMesh],
    r: float,
    sign: int,
    full: bool,
    smart: bool,
    clean_shells: bool,
    low_cut: float,
    partition_cap: bool,
    thresholds: tuple[float, float, float],
) -> tuple[list[CardMesh], list[CardMesh], dict[int, int], dict[int, str], set[int], set[int]]:
    """Classify each card into main, cap, underlay, lower-back, or excluded buckets."""
    main: list[CardMesh] = []
    cap: list[CardMesh] = []
    regions: dict[int, int] = {}
    excluded: dict[int, str] = {}
    underlay: set[int] = set()
    lower_back: set[int] = set()

    for c in cards:
        p = c.vertices / r
        lo, hi = p.min(0), p.max(0)
        span = hi - lo
        face = sign * c.out_dot
        if full and smart:
            status = _smart_card_status(c, p, hi, span, face, r, low_cut, clean_shells, thresholds)
            if status == "underlay":
                underlay.add(c.island_id)
            elif status == "lower_back":
                lower_back.add(c.island_id)
                main.append(c)
                regions[c.island_id] = BACK
                continue
            elif status:
                excluded[c.island_id] = status
                continue
        if full and partition_cap and _is_cap_card(p, lo, hi, span, face):
            cap.append(c)
            continue
        main.append(c)
        regions[c.island_id] = _assign_card_region(p, lo, span, c.island_id in underlay)

    return main, cap, regions, excluded, underlay, lower_back


def _finalize_layout_regions(
    cards: list[CardMesh],
    main: list[CardMesh],
    cap: list[CardMesh],
    regions: dict[int, int],
    excluded: dict[int, str],
    lower_back: set[int],
    r: float,
    full: bool,
    smart: bool,
) -> tuple[bool, list[CardMesh], list[CardMesh], dict[int, int], dict[int, str]]:
    """Promote attached hanging back chains and apply partial-input fallback when empty."""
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
    return full, main, cap, regions, excluded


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
    full, sign = _detect_full_head_and_winding(cards, cloud, r)
    thresholds = _fragment_thresholds(cards, r, full, smart)
    main, cap, regions, excluded, underlay, lower_back = _classify_layout_cards(
        cards, r, sign, full, smart, clean_shells, low_cut, partition_cap, thresholds
    )
    full, main, cap, regions, excluded = _finalize_layout_regions(
        cards, main, cap, regions, excluded, lower_back, r, full, smart
    )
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


def _trace_back_underlay(
    group: list[CardMesh],
    face_weights: np.ndarray,
    underlay: set[int],
    n: int,
    radius: float,
    seed: int,
    options: dict[str, Any],
) -> tuple[dict[str, Any] | None, list[CardMesh], np.ndarray, int]:
    """Use a separate, bounded draw for nape panels so underlays do not displace rear locks."""
    upper = [c for c in group if c.island_id not in underlay]
    lower = [c for c in group if c.island_id in underlay]
    reserve = min(int(n * 0.24), int(n * len(lower) / (len(lower) + 2)))
    if not (upper and reserve):
        return None, group, face_weights, n
    backing: dict[str, Any] | None = None
    try:
        backing = trace_isolines(
            lower,
            np.zeros(3),
            count=reserve,
            seed=seed + 17,
            guard_radius=radius,
            root_floor=-np.inf,
            **options,
        )
    except NoOpenPaths:
        pass
    else:
        backing["regions"] = np.full(reserve, BACK, np.int32)
        n -= reserve
    use = np.repeat(
        [c.island_id not in underlay for c in group],
        [len(c.faces) for c in group],
    )
    return backing, upper, face_weights[use], n


def _compute_back_root_floor(group: list[CardMesh], layout: Layout) -> float:
    """Compute the lowest permitted root height for the back region."""
    root_floor = -0.65 if layout.underlay else -0.05
    if layout.lower_back:
        for c in group:
            if c.island_id in layout.lower_back:
                root_floor = min(root_floor, float(c.vertices[:, 2].max()) / layout.radius - 0.10)
    return root_floor


def _trace_region_group(
    i: int,
    n: int,
    group: list[CardMesh],
    masks: dict[int, np.ndarray],
    layout: Layout,
    seed: int,
    smart: bool,
    options: dict[str, Any],
) -> tuple[list[dict[str, Any]], NoOpenPaths | None]:
    """Trace isolines for one region group, returning chunks and any NoOpenPaths error."""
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
    region_chunks: list[dict[str, Any]] = []
    if i == BACK and layout.underlay:
        backing, group, face_weights, n = _trace_back_underlay(
            group, face_weights, layout.underlay, n, layout.radius, seed, options
        )
        if backing is not None:
            region_chunks.append(backing)
    root_floor = _compute_back_root_floor(group, layout) if i == BACK else -0.05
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
    except NoOpenPaths as exc:
        return region_chunks, exc
    part["regions"] = np.full(n, i, np.int32)
    region_chunks.append(part)
    return region_chunks, None


def _merge_trace_chunks(chunks: list[dict[str, Any]], skipped: list[str]) -> dict[str, Any]:
    """Concatenate per-region trace dictionaries and merge axis counts."""
    result: dict[str, Any] = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0] if k != "axes"}
    result["axes"] = {
        key: sum(c["axes"].get(key, 0) for c in chunks)
        for key in sorted(set().union(*(c["axes"] for c in chunks)))
    }
    result["skipped"] = skipped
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
            region_chunks, err = _trace_region_group(
                i, int(n), groups[i], masks, layout, seed, smart, options
            )
            if err is not None:
                available[i] = False
                if not any(available):
                    raise err
                skipped.append(REGIONS[i])
                break
            chunks.extend(region_chunks)
        else:
            break
    return _merge_trace_chunks(chunks, skipped)
