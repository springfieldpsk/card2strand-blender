"""Geometry-only filtering and sampling budgets, in a Z-up, -Y forward head frame."""
from __future__ import annotations

from typing import Any

import numpy as np

from .color_sampling import bilinear_sample_image
from .islands import CardMesh
from .isoline import NoOpenPaths, trace_isolines
from .region_layout import ACCENT as ACCENT
from .region_layout import BACK as BACK
from .region_layout import CROWN as CROWN
from .region_layout import FRONT as FRONT
from .region_layout import REGIONS as REGIONS
from .region_layout import SIDE as SIDE
from .region_layout import Layout as Layout
from .region_layout import _hanging_back_ids as _hanging_back_ids
from .region_layout import _near_vertices as _near_vertices
from .region_layout import estimate_origin as estimate_origin
from .region_layout import head_layout as head_layout

__all__ = [
    "ACCENT",
    "BACK",
    "CROWN",
    "FRONT",
    "REGIONS",
    "SIDE",
    "Layout",
    "_hanging_back_ids",
    "_near_vertices",
    "accent_masks",
    "allocate",
    "estimate_origin",
    "head_layout",
    "trace_regions",
]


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
