"""Bind a groom to the evaluated cards once and audit the actual GN result."""
from __future__ import annotations

from collections.abc import Sequence
import time
from typing import Any

import bpy
import numpy as np

from ..core.braid import band_card, braid_paths
from ..core.color_sampling import sample_card_textures
from ..core.crown import comb_dome, sample_crown_color, splice_roots
from ..core.fringe_layers import FringeLayers, layer_fringe
from ..core.guides import comb, limit_bends
from ..core.regions import BACK, CROWN, REGIONS, trace_regions
from ..core.silhouette import shape_back
from ..core.strand_volume import StrandVolume, project_volume, volume_offsets
from .clearance import avoid, colliders
from .curves_builder import create_hair_curves_object, remove_output
from .guide_curves import read_guides
from .live_audit import (
    _audit_live,
    _bad_volume,
    _evaluated,
    _polish_volume,
    _prescreen_volume,
    _quality,
    _read,
    _topology,
    _write,
    check_source,
)
from .live_braid import _create_braid, _nearby_braid_color
from .live_crown import _clear_crown
from .surface_follow import attach_surface_follow, set_live_collision_enabled

__all__ = [
    "_topology", "check_source", "_read", "_write", "_evaluated", "_quality", "_polish_volume",
    "_bad_volume", "_prescreen_volume", "audit_live", "_audit_live", "_nearby_braid_color",
    "_create_braid", "_clear_crown", "generate_live",
]


def audit_live(obj: bpy.types.Object | None, *, metrics: bool = False) -> str | tuple[str, float, float]:
    """Recompute root anchors independently on the current evaluated source."""
    return _audit_live(obj, metrics=metrics, evaluate_fn=_evaluated)


def _style(
    points: np.ndarray, settings: Any, head_radius: float = 0.105
) -> tuple[Any, np.ndarray, np.ndarray, np.ndarray]:
    recipe = StrandVolume(
        bundle_size=settings.bundle_size, seed=settings.seed, sweep=settings.sweep,
        spread=settings.spread, clump=settings.volume_clump, stagger=settings.stagger,
        contrast=settings.contrast, radius_scale=settings.radius_scale, max_shift_mm=settings.max_shift_mm,
        wisp_fraction=settings.wisp_fraction, undercoat=settings.undercoat,
        flyaway_scale=settings.flyaway_scale, head_radius=head_radius,
    )
    layers = np.full(len(points), -1, np.int32)
    if settings.fringe_layers:
        x, y, z = (
            v * 0.001 for v in (settings.fringe_width_mm, settings.fringe_front_mm, settings.fringe_height_mm)
        )
        fringe = FringeLayers((-x, -1.0, -z), (x, -y, z), seed=settings.seed, head_radius=head_radius)
        delta, width, tone, fuzz, layers = layer_fringe(points, fringe)
        delta[:, :3] = 0.0
        points = points + delta
    locks = volume_offsets(points, recipe, layers=layers)
    if settings.fringe_layers:
        locks.offset[:] += delta
        locks.width[:] *= width
        locks.tone[:] *= tone
        locks.wisps[:] |= layers == 2
    else:
        fuzz = np.zeros(points.shape[:2], np.float32)
    profile = np.linspace(0.0, 1.0, points.shape[1])[None, :]
    fuzz = np.maximum(fuzz, np.where(locks.wisps[:, None], 0.82 + 0.18 * profile, 0.04 * profile**2))
    radii = (
        settings.root_radius_mm * 0.001 * (0.66 + 0.34 * np.minimum(1.0, profile * 5))
        * (1 - (1 - settings.tip_radius_ratio) * profile**2.4) * locks.width
    )
    return locks, layers, radii, fuzz


def _groom(
    obj: bpy.types.Object,
    points: np.ndarray,
    axes: Sequence[np.ndarray],
    trace: dict[str, Any],
    locks: Any,
    settings: Any,
    center: np.ndarray,
    rotation: np.ndarray,
    radius: float,
    obstacles: Sequence[Any],
) -> bool:
    n = len(locks.bundle_id)
    base = (points[:n] - center) @ rotation
    guides = None
    if settings.guide_mode == "CURVE":
        guides = read_guides(settings.guide_object, center, rotation)
    strength = settings.guide_strength if settings.guide_mode != "OFF" else 0.0
    guided = comb(base, locks.bundle_id, strength, guides, 0.001 * settings.guide_radius_mm)
    if settings.tail_gather or settings.rear_fill or settings.tail_fullness or settings.tail_curl:
        guided, gathered = shape_back(
            guided, trace["regions"][:n] == BACK, radius, gather_strength=settings.tail_gather,
            gap_strength=settings.rear_fill, seed=settings.seed + 29, fullness=settings.tail_fullness,
            curl=settings.tail_curl,
        )
        groups = np.zeros(len(points), np.int32)
        if settings.tail_gather or settings.tail_fullness or settings.tail_curl:
            groups[gathered] = 1
        _write(obj.data, "tail_group", groups, "CURVE")
        obj["c2s_tail"] = int(groups.sum())
    clear = avoid(
        guided, trace["strand_radii"][:n], radius, 0.001 * settings.collider_clearance_mm,
        obstacles[0], obstacles[1], radius * settings.collision_ceiling,
        shoulder_drape=settings.shoulder_drape,
    )
    solved = limit_bends(base, clear)
    obj["c2s_guided"] = int((np.linalg.norm(guided - base, axis=2).max(1) > 0.00001).sum())
    obj["c2s_avoided"] = int((np.linalg.norm(clear - guided, axis=2).max(1) > 0.00001).sum())
    delta = (solved - base) @ rotation.T
    side, tangent = axes[1][:n], axes[2][:n]
    local = np.zeros_like(points)
    for i, axis in enumerate((np.cross(tangent, side), side, tangent)):
        local[:n, :, i] = np.einsum("ijk,ijk->ij", delta, axis)
    # Avoid partial offsets and kinks on degenerate surface frames.
    reliable = np.minimum(np.linalg.norm(side, axis=2), np.linalg.norm(tangent, axis=2))
    local[np.flatnonzero(reliable.min(1) < 0.99)] = 0.0
    if not local.any():
        return False
    obj.data.attributes["groom_delta"].data.foreach_set("vector", local.ravel())
    obj.data.update_tag()
    return True


def _bind(
    obj: bpy.types.Object,
    source: bpy.types.Object,
    trace: dict[str, Any],
    locks: Any,
    layers: np.ndarray,
    fuzz: np.ndarray,
    settings: Any,
    center: np.ndarray,
    rotation: np.ndarray,
    radius: float,
    obstacles: Sequence[Any],
) -> str | tuple[str, float, float]:
    data = obj.data
    for name in ("edge_a", "edge_b", "face_c", "edge_t", "face_t"):
        _write(data, name, trace[name])
    n = len(locks.bundle_id)
    count = len(trace["positions"]) - n
    _write(data, "hair_region", trace["regions"], "CURVE")
    _write(data, "bundle_id", np.pad(locks.bundle_id, (0, count), constant_values=-1), "CURVE")
    _write(data, "fringe_layer", np.pad(layers, (0, count), constant_values=-1), "CURVE")
    _write(data, "fuzz", np.pad(fuzz, ((0, count), (0, 0))))
    if count:
        _write(data, "crown_bridge", trace["crown_bridge"], "CURVE")
        obj["c2s_bridge"] = int(trace["crown_bridge"].sum())
        crown = data.attributes.new("is_crown", "BOOLEAN", "CURVE")
        crown.data.foreach_set("value", trace["regions"] == CROWN)
        local = data.attributes.new("crown_coord", "FLOAT_VECTOR", "POINT")
        local.data.foreach_set("vector", trace["crown_coord"].ravel())
    if "strand_colors" not in trace:
        _write(data, "hair_tone", trace["tone"])
    groom = (settings.guide_mode != "OFF" or any(obstacles) or settings.tail_gather or
             settings.rear_fill or settings.tail_fullness or settings.tail_curl)
    if groom:
        data.attributes.new("groom_delta", "FLOAT_VECTOR", "POINT")
    use_live = bool(settings.live_collision and (settings.collider_mesh or settings.collision_collection))
    axes = attach_surface_follow(
        obj, source, live_collision=use_live, live_collision_viewport=settings.live_collision_viewport,
        head_collider=settings.collider_mesh, clothing_collection=settings.collision_collection,
        head_center_obj=settings.head_center_obj, clearance_m=0.001 * settings.collider_clearance_mm,
        ceiling_z=radius * settings.collision_ceiling, head_radius=radius,
    )
    # Render-only collision is already bypassed by the viewport switch.
    toggle_live = use_live and settings.live_collision_viewport
    if toggle_live:
        set_live_collision_enabled(obj, False)
    base = trace["positions"]
    shift = np.zeros_like(base)
    main_shift, main_axes = shift[:n], [ax[:n] for ax in axes]
    main_shift[:] = project_volume(
        locks.offset, main_axes[0], main_axes[1], main_axes[2], maximum=settings.max_shift_mm * 0.001
    )
    if main_shift[:, 0].any():
        raise ValueError("Volume displaced the root anchors.")
    _prescreen_volume(base[:n], main_shift, main_axes)
    # Verify in Blender, with at most two retries for numerical disagreements.
    for attempt in range(3):
        for i, name in enumerate(("lift", "drift", "ext")):
            _write(data, name, shift[..., i])
        data.update_tag()
        actual = _evaluated(obj)
        bad = _bad_volume(actual[:n])
        if attempt == 2 or not bad.any() or not main_shift[bad].any():
            break
        main_shift[bad] *= 0.5 if attempt == 0 else 0.0
    if np.max(np.abs(actual[:, 0] - base[:, 0])) > 5.0e-6:
        raise ValueError("Surface Follow source differs from traced cards. Check modifiers and transforms.")
    groomed = groom and _groom(obj, actual, axes, trace, locks, settings, center, rotation, radius, obstacles)
    moved = count and any(obstacles) and _clear_crown(
        obj, actual, trace, n, center, rotation, radius, obstacles
    )
    if toggle_live:
        set_live_collision_enabled(obj, True)
    if groomed or moved or toggle_live:
        rest_roots = actual[:n if moved else None, 0].copy()
        actual = _evaluated(obj)
        if not np.array_equal(actual[:len(rest_roots), 0], rest_roots):
            raise ValueError("Groom or live collision displaced the root anchors.")
    obj["c2s_steps"] = settings.points_per_strand
    obj["c2s_main"] = n
    obj["c2s_crown"] = count
    obj["c2s_topology"] = _topology(source.evaluated_get(bpy.context.evaluated_depsgraph_get()).data)
    report = _audit_live(obj, points=actual)
    data.attributes["position"].data.foreach_set("vector", actual.ravel())
    data.update_tag()
    return report


def _append_crown(
    trace: dict[str, Any], layout: Any, settings: Any, obstacles: Sequence[Any]
) -> None:
    count = max(1, round(settings.n_strands * settings.crown_ratio))
    steps = settings.points_per_strand
    band = None
    if settings.temple_sweep and band_card(layout) is not None:
        paths = braid_paths(layout, "AUTO", None, 0.20 * layout.radius, 0.0)
        band = paths[0] if paths else None
    crown = comb_dome(
        layout, count=count, steps=steps, seed=settings.seed + 17, parting=settings.crown_part,
        loft=0.001 * settings.crown_loft / layout.radius, softness=settings.crown_softness,
        temples=settings.temple_sweep, band=band, main=trace["positions"],
        part_depth=settings.crown_part_depth,
    )

    def blocked(paths: np.ndarray) -> np.ndarray:
        flags = np.zeros(len(paths), bool)
        for collider in obstacles:
            if collider:
                flags |= collider.crossings(paths)
        return flags

    bridge = splice_roots(
        crown, trace["positions"], layout.radius, settings.crown_blend, settings.seed + 33,
        blocked if any(obstacles) else None, softness=settings.crown_softness,
        part_depth=settings.crown_part_depth,
    )
    trace["crown_bridge"] = np.zeros(settings.n_strands + count, np.int32)
    if bridge is not None:
        trace["crown_bridge"][settings.n_strands + bridge[0]] = 1
    trace["crown_support"] = crown["support"]
    trace["crown_coord"] = np.pad(crown["local"].astype("f"), ((settings.n_strands, 0), (0, 0), (0, 0)))
    for key, index in zip(("edge_a", "edge_b", "face_c"), crown["ids"]):
        trace[key] = np.pad(trace[key], ((0, count), (0, 0)), constant_values=index)
    for key in ("edge_t", "face_t"):
        trace[key] = np.pad(trace[key], ((0, count), (0, 0)))
    trace["regions"] = np.pad(trace["regions"], (0, count), constant_values=CROWN)
    trace["is_flyaway"] = np.pad(trace["is_flyaway"], (0, count))
    trace["card_ids"] = np.pad(trace["card_ids"], (0, count), constant_values=-1)
    if "strand_uvs" in trace:
        trace["strand_uvs"] = np.pad(trace["strand_uvs"], ((0, count), (0, 0), (0, 0)), constant_values=-1)
    if "strand_colors" in trace:
        base_color = sample_crown_color(
            crown["positions"], trace["positions"], trace["strand_colors"],
            crown["radii"], layout.radius, strength=settings.crown_color_match,
        )
        color = base_color * crown["tone"][..., None]
        if bridge is not None:
            dest, take = bridge
            blend = np.linspace(0.0, 0.88, steps)[None, :, None]
            samples = trace["strand_colors"][take, :max(2, steps // 5)].mean(1)
            color[dest] = color[dest] * (1 - blend) + samples[:, None] * blend
        trace["strand_colors"] = np.concatenate([trace["strand_colors"], color])
    trace["positions"] = np.concatenate([trace["positions"], crown["positions"]])
    trace["tone"] = np.concatenate([trace["tone"], crown["tone"]])
    trace["strand_radii"] = np.concatenate([
        trace["strand_radii"], 0.00044 * settings.root_radius_mm * crown["width"],
    ])


def generate_live(
    source: bpy.types.Object,
    layout: Any,
    center: np.ndarray,
    rotation: np.ndarray,
    texture: Any,
    settings: Any,
    collection: bpy.types.Collection,
    name: str,
) -> tuple[bpy.types.Object, str]:
    start = time.perf_counter()
    check_source(source)
    obstacles = colliders(settings, source, center, rotation)
    skull = layout.radius if layout.full_head and settings.smart_filter else 0.0
    head_collider = obstacles[0]
    root_filter = (
        (lambda paths: head_collider.open_roots(paths, skull)) if head_collider is not None else None
    )
    weights = (
        (settings.density_back, settings.density_front, settings.density_side, settings.density_accent)
        if settings.region_density else None
    )
    trace = trace_regions(
        layout, texture, count=settings.n_strands, steps=settings.points_per_strand, seed=settings.seed,
        min_length=settings.min_lock_length_mm * 0.001,
        axis=settings.flow_axis if settings.flow_axis != "FIELD" else "AUTO",
        weights=weights, reverse=settings.reverse_flow, threshold=settings.accent_threshold,
        smart=settings.smart_filter, root_filter=root_filter,
    )
    points = trace["positions"]
    locks, layers, radii, fuzz = _style(
        points, settings, head_radius=layout.radius if layout.full_head else 0.105
    )
    if layout.full_head and settings.region_density:
        # Compensate for density in fine fringe and temple regions.
        radii *= np.take([0.91, 0.54, 0.77, 0.78], trace["regions"])[:, None]
    if layout.full_head and settings.generate_crown:
        q = points / layout.radius
        up = np.clip((q[:, :, 2] - 0.56) / 0.54, 0.0, 1.0)
        near = np.clip((1.48 - np.linalg.norm(q[:, :, :2], axis=2)) / 0.40, 0.0, 1.0)
        damp = settings.crown_guard * up * up * (3 - 2 * up) * near
        locks.offset[:] *= 1 - damp[..., None]
        fuzz *= 1 - damp
    trace["strand_radii"], trace["is_flyaway"], trace["tone"] = radii, locks.wisps, locks.tone
    card_mat_map = {c.island_id: c.material_index for c in layout.main + layout.cap}
    if texture is not None and "strand_uvs" in trace:
        trace["strand_colors"] = sample_card_textures(
            texture, trace["card_ids"], card_mat_map, trace["strand_uvs"]
        ) * locks.tone[..., None]
    n_cards = len(np.unique(trace["card_ids"]))
    if layout.full_head and settings.generate_crown:
        _append_crown(trace, layout, settings, obstacles)
    trace["positions"] = (trace["positions"] @ rotation.T + center).astype("f")
    locks.offset[:] = locks.offset @ rotation.T
    obj = create_hair_curves_object(name, trace, collection=collection, replace_existing=False)
    try:
        audit = _bind(
            obj, source, trace, locks, layers, fuzz, settings, center, rotation, layout.radius, obstacles
        )
        braid = _create_braid(
            obj, source, layout, center, rotation, trace, settings, collection, name,
            texture=texture, card_mat_map=card_mat_map, obstacles=obstacles,
            clear_crown_fn=_clear_crown, evaluate_fn=_evaluated, audit_fn=_audit_live,
        )
        obj["c2s_braid"] = braid
        counts = np.bincount(trace["regions"], minlength=len(REGIONS))
        obj["c2s_region_counts"] = counts.tolist()
        obj["c2s_radius_mm"] = 1000 * layout.radius
        obj["c2s_filtered_cards"] = len(layout.excluded)
        distribution = " ".join(f"{key} {n}" for key, n in zip(REGIONS, counts))
        summary = (
            f"Next Gen {settings.n_strands:,} × {settings.points_per_strand} | "
            f"{n_cards}/{len(layout.main)} cards | {distribution} | "
            f"{int(locks.bundle_id.max()) + 1} locks | {int(locks.wisps.sum())} wisps | "
            f"{int((layers >= 0).sum())} fringe | "
            f"{obj.get('c2s_bridge', 0)} bridge | {obj.get('c2s_tail', 0)} gathered | {braid} braid | "
            f"{obj.get('c2s_guided', 0)} guided | {obj.get('c2s_avoided', 0)} adjusted | "
            f"{'UV color' if 'strand_colors' in trace else 'Fallback color'} | "
            f"{audit} | {time.perf_counter() - start:.2f}s"
        )
        if trace.get("skipped"):
            summary += " | No open paths: " + ", ".join(trace["skipped"])
        return obj, summary
    except Exception:
        remove_output(obj)
        raise
