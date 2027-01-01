"""Live braid weaving, binding, and color matching helpers."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from ..core.braid import band_cards, bind_braid_spines, braid_paths, ease_crossovers, weave
from ..core.color_sampling import sample_card_textures
from ..core.crown import _supports, frame
from ..core.guides import resample
from ..core.regions import CROWN
from ..core.silhouette import smooth
from ..core.strand_volume import project_volume
from .curves_builder import create_hair_curves_object
from .guide_curves import read_guides
from .live_audit import _audit_live, _evaluated, _write
from .surface_follow import attach_surface_follow


def _nearby_braid_color(
    paths: list[np.ndarray],
    positions: np.ndarray,
    colors: np.ndarray,
    center: np.ndarray,
    rotation: np.ndarray,
) -> np.ndarray:
    """Give each guide equal weight, regardless of its control point density."""
    # Bound the search cost for dense grooms and sample the entire shaft.
    knots = np.linspace(0, positions.shape[1] - 1, min(9, positions.shape[1]), dtype=int)
    main = (positions[:, knots] - center) @ rotation
    nearest: list[int] = []
    k = min(8, len(main))
    for path in paths:
        for waypoint in resample(path, 17):
            delta = main - waypoint
            distance_sq = np.einsum("ijk,ijk->ij", delta, delta).min(axis=1)
            nearest.extend(np.argpartition(distance_sq, k - 1)[:k])
    return np.median(colors[nearest], axis=(0, 1))


def _sample_braid_color(
    trace: dict[str, Any],
    settings: Any,
    layout: Any,
    paths: list[np.ndarray],
    woven_tone: np.ndarray,
    center: np.ndarray,
    rotation: np.ndarray,
    texture: Any,
    card_mat_map: dict[int, int] | None,
) -> np.ndarray:
    global_rgb = np.median(trace["strand_colors"][:settings.n_strands:8], axis=(0, 1))
    braid_base = global_rgb
    match = settings.crown_color_match
    if match > 0.0:
        cards = band_cards(layout) if settings.braid_mode == "AUTO" else []

        def local_color(card: Any, guides: list[np.ndarray]) -> np.ndarray:
            if card is None or card.uvs is None or texture is None:
                return _nearby_braid_color(
                    guides,
                    trace["positions"][:settings.n_strands],
                    trace["strand_colors"][:settings.n_strands],
                    center,
                    rotation,
                )
            rgb = sample_card_textures(
                texture,
                np.full(len(card.uvs), card.island_id, np.int32),
                card_mat_map or {card.island_id: card.material_index},
                card.uvs,
            )
            visible = rgb.max(axis=1) > 0.01
            return np.median(rgb[visible] if visible.any() else rgb, axis=0)

        if len(cards) == len(paths) > 1:
            # weave concatenates equal-sized plaits in guide order for both bindings.
            colors = [local_color(card, [path]) for card, path in zip(cards, paths)]
            local_rgb = np.repeat(colors, settings.braid_strands, axis=0)[:, None, :]
        else:
            local_rgb = local_color(cards[0] if len(cards) == 1 else None, paths)
        braid_base = global_rgb * (1.0 - match) + local_rgb * match
    return braid_base * woven_tone[..., None]


def _create_braid(
    parent: Any,
    source: Any,
    layout: Any,
    center: np.ndarray,
    rotation: np.ndarray,
    trace: dict[str, Any],
    settings: Any,
    collection: Any,
    name: str,
    *,
    texture: Any = None,
    card_mat_map: dict[int, int] | None = None,
    obstacles: tuple[Any, ...] = (),
    clear_crown_fn: Callable[..., bool] | None = None,
    evaluate_fn: Callable[[Any], np.ndarray] | None = None,
    audit_fn: Callable[..., Any] | None = None,
) -> int:
    eval_fn = evaluate_fn or _evaluated
    check_fn = audit_fn or _audit_live
    guides = None
    if settings.braid_mode == "CURVE":
        guides = read_guides(settings.braid_object, center, rotation)
    width = settings.braid_width * layout.radius
    paths = braid_paths(layout, settings.braid_mode, guides, width, 0.001 * settings.braid_outset)
    if not paths:
        return 0
    surface = settings.braid_bind_mode == "SURFACE"
    woven = weave(
        paths,
        width=width,
        pitch=settings.braid_pitch * layout.radius,
        per_path=settings.braid_strands,
        seed=settings.seed + 73,
        head_radius=layout.radius,
        variation=settings.braid_variation,
        end_stagger=settings.braid_taper_stagger,
        return_spines=surface,
    )
    p = woven["positions"]
    if settings.braid_mode == "AUTO":
        ease_crossovers(p)
    n, steps = p.shape[:2]
    if guides and settings.braid_taper_stagger:
        # Keep the authored attachment close to its guide while preserving
        # individual root stagger. Fade the correction over the tapered end.
        root_weight = settings.braid_taper_stagger * (1.0 - smooth(np.linspace(0.0, 1.0, steps) / 0.14))
        for plait, guide in zip(p.reshape(len(paths), -1, steps, 3), paths):
            correction = guide[0] - plait[:, 0].mean(0)
            plait += root_weight[:, None] * correction
    result: dict[str, Any] = dict(
        positions=p @ rotation.T + center,
        strand_radii=0.00052 * settings.root_radius_mm * woven["width"],
        card_ids=np.full(n, -1),
        is_flyaway=np.zeros(n, bool),
    )
    if surface:
        binding = bind_braid_spines(woven["spines"], layout.main + layout.cap)
        path_id = woven["path_id"]
    else:
        ids, support = _supports(layout)
        local = np.ascontiguousarray((p - support[0]) @ frame(support).T, dtype=np.float32)
        result.update(crown_coord=local, crown_support=support)
    if "strand_colors" in trace:
        result["strand_colors"] = _sample_braid_color(
            trace, settings, layout, paths, woven["tone"], center, rotation, texture, card_mat_map
        )
    obj = create_hair_curves_object(name + " • Braid", result, collection=collection)
    obj.parent = parent
    obj["c2s_plait"] = len(paths)
    obj["c2s_topology"] = parent["c2s_topology"]
    obj["c2s_steps"] = steps
    data = obj.data
    actual = None
    zeros = np.zeros((n, steps), np.float32)
    _write(data, "fuzz", zeros)
    _write(data, "hair_region", np.full(n, CROWN + 1, np.int32), "CURVE")
    _write(data, "bundle_id", woven["bundle_id"], "CURVE")
    _write(data, "hair_tone", woven["tone"])
    if surface:
        for key in ("edge_a", "edge_b", "face_c", "edge_t", "face_t"):
            _write(data, key, binding[key][path_id])
        _write(data, "braid_path", path_id, "CURVE")
        for key in ("lift", "drift", "ext"):
            _write(data, key, zeros)
        axes = attach_surface_follow(obj, source)
        spine = binding["spine_base"][path_id]
        shift = project_volume(
            (p - spine) @ rotation.T, axes[0], axes[1], axes[2], maximum=max(0.15, 4.0 * width)
        )
        for i, key in enumerate(("lift", "drift", "ext")):
            _write(data, key, shift[..., i])
        data.update_tag()
        actual = eval_fn(obj)
        # Reject collapsed frames instead of silently flattening whole plies.
        if np.linalg.norm(actual - result["positions"], axis=2).max() > 0.0005:
            raise ValueError(
                "Cannot reconstruct braid within 0.5 mm. Move the guide closer to continuous cards."
            )
        obj["c2s_braid_bind"] = "SURFACE"
        root = spine[:, 0] @ rotation.T + center
        obj["c2s_braid_max_root_offset"] = float(np.linalg.norm(actual[:, 0] - root, axis=1).max())
    else:
        for key, index in zip(("edge_a", "edge_b", "face_c"), ids):
            _write(data, key, np.full((n, steps), index, np.int32))
        for key in ("edge_t", "face_t"):
            _write(data, key, zeros)
        data.attributes.new("is_crown", "BOOLEAN", "CURVE").data.foreach_set("value", np.ones(n, bool))
        data.attributes.new("crown_coord", "FLOAT_VECTOR", "POINT").data.foreach_set(
            "vector", local.ravel()
        )
        attach_surface_follow(obj, source)
        if any(obstacles) and clear_crown_fn is not None:
            actual = eval_fn(obj)
            if clear_crown_fn(obj, actual, result, 0, center, rotation, layout.radius, obstacles):
                actual = eval_fn(obj)
    check_fn(obj, points=actual)
    if actual is not None:
        data.attributes["position"].data.foreach_set("vector", actual.ravel())
        data.update_tag()
    return n
