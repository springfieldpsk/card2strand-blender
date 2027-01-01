"""Bind a groom to the evaluated cards once and audit the actual GN result."""
from __future__ import annotations

import hashlib
import time

import bpy
import numpy as np

from ..core.color_sampling import sample_card_textures
from ..core.fringe_layers import FringeLayers, layer_fringe
from ..core.crown import comb_dome, frame, sample_crown_color, splice_roots, _supports
from ..core.braid import band_card, band_cards, bind_braid_spines, braid_paths, ease_crossovers, weave
from ..core.silhouette import shape_back, smooth
from ..core.guides import comb, limit_bends, resample
from .clearance import avoid, colliders
from .guide_curves import read_guides
from ..core.regions import BACK, CROWN, REGIONS, trace_regions
from ..core.strand_volume import StrandVolume, project_volume, volume_offsets
from .curves_builder import create_hair_curves_object, remove_output
from .surface_follow import attach_surface_follow, set_live_collision_enabled


def _topology(mesh):
    indices = np.empty(len(mesh.loops), np.int32)
    mesh.loops.foreach_get("vertex_index", indices)
    return f"{len(mesh.vertices)}:{len(mesh.polygons)}:{hashlib.sha256(indices).hexdigest()}"


def check_source(source):
    if source is None or source.type != "MESH":
        raise ValueError("Missing Hair Cards mesh. Reassign it in Surface Follow.")
    for mod in source.modifiers:
        if mod.type in {"SUBSURF", "MULTIRES"} and mod.show_viewport and mod.show_render:
            if mod.levels != mod.render_levels:
                raise ValueError(f"Match viewport and render levels on '{mod.name}' before binding.")
        if mod.show_viewport != mod.show_render and mod.type in {
            "SUBSURF", "MULTIRES", "NODES", "DECIMATE", "ARRAY", "MIRROR", "SOLIDIFY", "REMESH", "WELD",
        }:
            raise ValueError(f"Match viewport and render visibility on '{mod.name}' before binding.")


def _read(data, key, width=1):
    attr = data.attributes[key]
    result = np.empty(len(attr.data) * width, np.int32 if attr.data_type == "INT" else np.float32)
    attr.data.foreach_get("vector" if width > 1 else "value", result)
    return result.reshape(-1, width) if width > 1 else result


def _write(data, key, values, domain="POINT"):
    integer = values.dtype.kind in "iu"
    attr = data.attributes.get(key) or data.attributes.new(key, "INT" if integer else "FLOAT", domain)
    attr.data.foreach_set("value", np.ascontiguousarray(values, dtype=np.int32 if integer else np.float32).ravel())


def _evaluated(obj):
    data = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    points = _read(data, "position", 3).reshape(len(data.curves), -1, 3)
    if not np.isfinite(points).all():
        raise ValueError("Non-finite evaluated coordinates. Check the source mesh.")
    return points


def _quality(points):
    segments = np.diff(points, axis=1)
    lengths = np.sqrt(np.einsum("ijk,ijk->ij", segments, segments))
    segments /= np.maximum(lengths[..., None], 1.e-10)
    cosine = np.einsum("ijk,ijk->ij", segments[:, 1:], segments[:, :-1])
    return lengths.min(1), cosine.min(1)


def _polish_volume(base, offset):
    """Mirror Surface Follow's open-curve Blur Attribute and endpoint selection."""
    p = base + offset
    w = .42
    for _ in range(2):
        # Blender weights the point by 1 and each available neighbour by w.
        q = np.empty_like(p)
        q[:, 1:-1] = (p[:, 1:-1] + w * (p[:, :-2] + p[:, 2:])) / (1 + 2*w)
        q[:, 0] = (p[:, 0] + w * p[:, 1]) / (1 + w)
        q[:, -1] = (p[:, -1] + w * p[:, -2]) / (1 + w)
        p = q
    # Set Position excludes roots only after both iterations.
    p[:, 0] = base[:, 0]
    return p


def _bad_volume(points):
    shortest, cosine = _quality(points)
    return (cosine < .35) | (shortest < .00003)


def _prescreen_volume(base_main, shift_main, axes_main):
    """Attenuate in place, revisiting only strands that failed the previous pass."""
    offset = shift_main[..., :1] * axes_main[0]
    for i in (1, 2):
        offset += shift_main[..., i:i+1] * axes_main[i]
    rows = np.arange(len(base_main))
    base = base_main
    for attempt in range(6):
        bad = _bad_volume(_polish_volume(base, offset))
        if not bad.any():
            break
        rows = rows[bad]
        factor = .5 if attempt < 4 else 0.
        shift_main[rows] *= factor
        base = base_main[rows]
        offset = offset[bad] * factor


def audit_live(obj, *, metrics=False):
    """Recompute root anchors independently on the current evaluated source."""
    return _audit_live(obj, metrics=metrics)


def _audit_live(obj, *, metrics=False, points=None):
    """Binding can reuse its last Blender read before storing the rest preview."""
    if obj is None or not obj.get("c2s_socket"):
        raise ValueError("Select a Next Gen output first.")
    mod = obj.modifiers.get("Hair • Surface Follow")
    if not mod or not mod.show_viewport or not mod.show_render:
        raise ValueError("Enable Hair • Surface Follow in viewport and render.")
    socket = obj["c2s_socket"]
    if hasattr(mod, "properties") and hasattr(mod.properties, "inputs"):
        source = getattr(mod.properties.inputs, socket).value
    else:
        source = mod.get(socket)
    check_source(source)
    graph = bpy.context.evaluated_depsgraph_get()
    cards = source.evaluated_get(graph)
    if _topology(cards.data) != obj["c2s_topology"]:
        raise ValueError("Card topology changed. Restore it or regenerate in the bind pose.")
    data = obj.data
    offsets = np.empty(len(data.curves) + 1, np.int32)
    data.curve_offset_data.foreach_get("value", offsets)
    if not len(data.curves) or not np.all(np.diff(offsets) == obj["c2s_steps"]):
        raise ValueError("Strand topology changed. Regenerate the hair.")
    roots = offsets[:-1]
    vertices = np.empty((len(cards.data.vertices), 3), np.float32)
    cards.data.vertices.foreach_get("co", vertices.ravel())
    matrix = np.asarray(obj.matrix_world.inverted() @ cards.matrix_world)
    vertices = vertices @ matrix[:3, :3].T + matrix[:3, 3]
    a, b, c = (vertices[_read(data, key)[roots]] for key in ("edge_a", "edge_b", "face_c"))
    edge = a + _read(data, "edge_t")[roots, None] * (b - a)
    expected = edge + _read(data, "face_t")[roots, None] * (c - edge)
    if "crown_coord" in data.attributes:
        crown = _read(data, "hair_region") >= CROWN
        anchor = np.flatnonzero(crown)[0]
        basis = frame([a[anchor], b[anchor], c[anchor]])
        coord = _read(data, "crown_coord", 3)[roots[crown]]
        expected[crown] = a[anchor] + coord @ basis
    if points is None:
        points = _evaluated(obj)
    if points.shape[:2] != (len(roots), obj["c2s_steps"]):
        raise ValueError("Evaluated curves no longer match bind topology.")
    delta = points[:, 0] - expected
    error = float(np.linalg.norm(delta, axis=1).max() * 1000)
    label = "root error"
    tolerance = .005
    if obj.get("c2s_plait") and "crown_coord" not in data.attributes:
        # All fibres of a path share one live frame. Fit its linear part
        # without a translation so root stagger cannot bias the spine check.
        label = "spine track error"
        tolerance = 2.
        error = max(0., error - 1000 * obj["c2s_braid_max_root_offset"])
        paths = (_read(data, "braid_path") if "braid_path" in data.attributes
                 else np.zeros(len(roots), np.int32))
        local = np.column_stack([_read(data, k)[roots] for k in ("lift", "drift", "ext")])
        for pid in np.unique(paths):
            mask = paths == pid
            offsets, observed = local[mask], delta[mask]
            basis = np.linalg.lstsq(offsets, observed, rcond=None)[0]
            residual = np.linalg.norm(observed - offsets @ basis, axis=1)
            error = max(error, float(residual.max() * 1000))
    shortest, cosine = _quality(points)
    bends = int((cosine < 0).sum())
    if error > tolerance or bends or shortest.min() < .00001:
        raise ValueError(f"Check bind pose: {label} {error:.4f} mm, {bends} folded strands, "
                         f"shortest segment {shortest.min() * 1000:.4f} mm.")
    if metrics:
        return label, error, float(shortest.min() * 1000)
    return f"{label} {error:.4f} mm | 0 folds | min segment {shortest.min() * 1000:.3f} mm"


def _style(points, settings, head_radius=0.105):
    recipe = StrandVolume(
        bundle_size=settings.bundle_size, seed=settings.seed, sweep=settings.sweep,
        spread=settings.spread, clump=settings.volume_clump, stagger=settings.stagger,
        contrast=settings.contrast, radius_scale=settings.radius_scale, max_shift_mm=settings.max_shift_mm,
        wisp_fraction=settings.wisp_fraction, undercoat=settings.undercoat, flyaway_scale=settings.flyaway_scale,
        head_radius=head_radius,
    )
    layers = np.full(len(points), -1, np.int32)
    if settings.fringe_layers:
        x, y, z = (v * .001 for v in (settings.fringe_width_mm, settings.fringe_front_mm,
                                      settings.fringe_height_mm))
        fringe = FringeLayers((-x, -1., -z), (x, -y, z), seed=settings.seed, head_radius=head_radius)
        delta, width, tone, fuzz, layers = layer_fringe(points, fringe)
        delta[:, :3] = 0.
        points = points + delta
    locks = volume_offsets(points, recipe, layers=layers)
    if settings.fringe_layers:
        locks.offset[:] += delta
        locks.width[:] *= width
        locks.tone[:] *= tone
        locks.wisps[:] |= layers == 2
    else:
        fuzz = np.zeros(points.shape[:2], np.float32)
    profile = np.linspace(0., 1., points.shape[1])[None, :]
    fuzz = np.maximum(fuzz, np.where(locks.wisps[:, None], .82 + .18 * profile, .04 * profile**2))
    radii = (settings.root_radius_mm * .001 * (.66 + .34 * np.minimum(1., profile * 5))
             * (1 - (1 - settings.tip_radius_ratio) * profile**2.4) * locks.width)
    return locks, layers, radii, fuzz


def _groom(obj, points, axes, trace, locks, settings, center, rotation, radius, obstacles):
    n = len(locks.bundle_id)
    base = (points[:n]-center) @ rotation
    guides = None
    if settings.guide_mode == "CURVE":
        guides = read_guides(settings.guide_object, center, rotation)
    strength = settings.guide_strength if settings.guide_mode != "OFF" else 0.
    guided = comb(base, locks.bundle_id, strength, guides, .001*settings.guide_radius_mm)
    if settings.tail_gather or settings.rear_fill or settings.tail_fullness or settings.tail_curl:
        guided, gathered = shape_back(
            guided, trace["regions"][:n] == BACK, radius, gather_strength=settings.tail_gather,
            gap_strength=settings.rear_fill, seed=settings.seed+29, fullness=settings.tail_fullness,
            curl=settings.tail_curl)
        groups = np.zeros(len(points), np.int32)
        if settings.tail_gather or settings.tail_fullness or settings.tail_curl:
            groups[gathered] = 1
        _write(obj.data, "tail_group", groups, "CURVE")
        obj["c2s_tail"] = int(groups.sum())
    clear = avoid(guided, trace["strand_radii"][:n], radius, .001*settings.collider_clearance_mm,
                  *obstacles, radius*settings.collision_ceiling, shoulder_drape=settings.shoulder_drape)
    solved = limit_bends(base, clear)
    obj["c2s_guided"] = int((np.linalg.norm(guided-base, axis=2).max(1) > .00001).sum())
    obj["c2s_avoided"] = int((np.linalg.norm(clear-guided, axis=2).max(1) > .00001).sum())
    delta = (solved-base) @ rotation.T
    side, tangent = axes[1][:n], axes[2][:n]
    local = np.zeros_like(points)
    for i, axis in enumerate((np.cross(tangent, side), side, tangent)):
        local[:n, :, i] = np.einsum("ijk,ijk->ij", delta, axis)
    # Avoid partial offsets and kinks on degenerate surface frames.
    reliable = np.minimum(np.linalg.norm(side, axis=2), np.linalg.norm(tangent, axis=2))
    local[np.flatnonzero(reliable.min(1) < .99)] = 0.
    if not local.any():
        return False
    obj.data.attributes["groom_delta"].data.foreach_set("vector", local.ravel())
    obj.data.update_tag()
    return True


def _clear_crown(obj, points, trace, n, center, rotation, radius, obstacles):
    """Try rigid shifts first, then expand stubborn arches along the skull."""
    p = (points[n:]-center) @ rotation
    radii = trace["strand_radii"][n:]
    margin = .00015
    active = [collider for collider in obstacles if collider]

    def blocked(q, widths):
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

    # grazing prunes whole curve boxes before doing segment or radius tests.
    # Only query escape normals on the collider each strand actually hit.
    hits = [c.grazing(p, radii, margin=margin) for c in active]
    rows = np.flatnonzero(np.logical_or.reduce(hits))
    if not len(rows):
        return False
    # Directions stay fixed because every trial starts at the original path.
    directions = []
    for collider, hit in zip(active, hits):
        if hit.any():
            direction = np.zeros((len(rows), 3))
            direction[hit[rows]] = collider.nearest_escape(p[hit], radii[hit], margin=margin)
            directions.append(direction)
    mid = p[rows, p.shape[1]//2] - [0., 0., .30*radius]
    directions.append(mid / np.maximum(np.linalg.norm(mid, axis=1, keepdims=True), 1.e-12))
    axes = ((0, 0, 1), (0, -1, 0), (0, 1, 0), (1, 0, 0), (-1, 0, 0), (0, 0, -1))
    directions.extend(np.broadcast_to(axis, mid.shape) for axis in axes)
    shift = np.zeros((len(p), 3))
    pending = np.arange(len(rows))
    for step in (.003, .006, .011, .018, .028, .042):
        for direction in directions:
            if not len(pending):
                break
            trial = direction[pending]
            use = trial.any(1)
            indices = rows[pending[use]]
            if not len(indices):
                continue
            delta = step * radius * trial[use]
            safe = ~blocked(p[indices] + delta[:, None], radii[indices])
            shift[indices[safe]] = delta[safe]
            cleared = np.zeros(len(pending), bool)
            cleared[use] = safe
            pending = pending[~cleared]
        if not len(pending):
            break
    if len(pending):
        # A single translation can clear one temple and bury the other.
        # Expand from the original polished knots, retaining the first safe shell.
        indices = rows[pending]
        radial = p[indices] - [0., 0., .30*radius]
        radial /= np.maximum(np.linalg.norm(radial, axis=2, keepdims=True), 1.e-12)
        knot_shift = np.zeros(p.shape)
        for step in (.006, .012, .020, .032, .048, .070, .100):
            delta = step * radius * radial
            safe = ~blocked(p[indices] + delta, radii[indices])
            knot_shift[indices[safe]] = delta[safe]
            if safe.all():
                indices = indices[:0]
                break
            indices, radial = indices[~safe], radial[~safe]
        if len(indices):
            # Elongated occiputs (e.g. skull-in-Body avatars) can protrude well
            # past a uniform shell; lift only knots buried inside each collider.
            q = p[indices]
            reach = .60 * radius
            need = np.zeros(q.shape[:2], np.float64)
            outer = q + reach * radial
            inward = -radial
            pad = radii[indices] + margin + .002
            for collider in active:
                lo, hi = collider.lo - pad[..., None], collider.hi + pad[..., None]
                seg_lo = np.minimum(q, outer)
                seg_hi = np.maximum(q, outer)
                cand = ((seg_lo <= hi) & (seg_hi >= lo)).all(2)
                ci, cj = np.nonzero(cand)
                cast = collider.tree.ray_cast
                for a, b in zip(ci.tolist(), cj.tolist()):
                    hit = cast(outer[a, b].tolist(), inward[a, b].tolist(), reach)[3]
                    if hit is not None:
                        depth = reach - hit + float(pad[a, b])
                        if depth > need[a, b]:
                            need[a, b] = depth
            if need.any():
                for _ in range(4):
                    blurred = need.copy()
                    blurred[:, 1:-1] = .25 * (need[:, :-2] + 2. * need[:, 1:-1] + need[:, 2:])
                    blurred[:, 0] = .5 * (need[:, 0] + need[:, 1])
                    blurred[:, -1] = .5 * (need[:, -2] + need[:, -1])
                    need = np.maximum(need, blurred)
                for _ in range(2):
                    blurred = need.copy()
                    blurred[:, 1:-1] = .25 * (need[:, :-2] + 2. * need[:, 1:-1] + need[:, 2:])
                    need = blurred
                delta = need[..., None] * radial
                still = blocked(q + delta, radii[indices])
                if still.any():
                    bump = (need[still] > 0.).astype(np.float64) * (.015 * radius)
                    delta[still] += bump[..., None] * radial[still]
                knot_shift[indices] = delta
        knot_shift += shift[:, None]
        shift = knot_shift
    if not shift.any():
        return False
    local = trace["crown_coord"]
    offset = shift @ frame(trace["crown_support"]).T
    local[n:] += offset if offset.ndim == 3 else offset[:, None]
    obj.data.attributes["crown_coord"].data.foreach_set("vector",local.ravel())
    obj.data.update_tag()
    return True


def _bind(obj, source, trace, locks, layers, fuzz, settings, center, rotation, radius, obstacles):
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
        head_center_obj=settings.head_center_obj, clearance_m=.001*settings.collider_clearance_mm,
        ceiling_z=radius*settings.collision_ceiling, head_radius=radius)
    # Render-only collision is already bypassed by the viewport switch.
    toggle_live = use_live and settings.live_collision_viewport
    if toggle_live:
        set_live_collision_enabled(obj, False)
    # The traced positions are unpolished. A zero-offset GN read would already
    # have blurred them, and the temporary axis capture needs no shift fields.
    base = trace["positions"]
    shift = np.zeros_like(base)
    main_shift = shift[:n]
    main_axes = [ax[:n] for ax in axes]
    main_shift[:] = project_volume(locks.offset, *main_axes, maximum=settings.max_shift_mm * .001)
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
        main_shift[bad] *= .5 if attempt == 0 else 0.
    if np.max(np.abs(actual[:, 0] - base[:, 0])) > 5.e-6:
        raise ValueError("Surface Follow source differs from traced cards. Check modifiers and transforms.")
    # Groom writes only main offsets, and clearance only crown coordinates.
    # Both can use the same polished read before one final GN evaluation.
    groomed = groom and _groom(
        obj, actual, axes, trace, locks, settings, center, rotation, radius, obstacles)
    moved = count and any(obstacles) and _clear_crown(
        obj, actual, trace, n, center, rotation, radius, obstacles)
    if toggle_live:
        set_live_collision_enabled(obj, True)
    if groomed or moved or toggle_live:
        # The independent audit below reconstructs translated crown anchors.
        rest_roots = actual[:n if moved else None, 0].copy()
        actual = _evaluated(obj)
        if not np.array_equal(actual[:len(rest_roots), 0], rest_roots):
            raise ValueError("Groom or live collision displaced the root anchors.")
    obj["c2s_steps"] = settings.points_per_strand
    obj["c2s_main"] = n
    obj["c2s_crown"] = count
    obj["c2s_topology"] = _topology(source.evaluated_get(bpy.context.evaluated_depsgraph_get()).data)
    report = _audit_live(obj, points=actual)
    # Surface Follow replaces these positions. Keep a preview for disabled modifiers.
    data.attributes["position"].data.foreach_set("vector", actual.ravel())
    data.update_tag()
    return report


def _append_crown(trace, layout, settings, obstacles):
    count = max(1, round(settings.n_strands * settings.crown_ratio))
    steps = settings.points_per_strand
    band = None
    if settings.temple_sweep and band_card(layout) is not None:
        paths = braid_paths(layout, "AUTO", None, .20*layout.radius, 0.)
        band = paths[0] if paths else None
    crown = comb_dome(layout, count=count, steps=steps, seed=settings.seed + 17,
                      parting=settings.crown_part, loft=.001*settings.crown_loft/layout.radius,
                      softness=settings.crown_softness, temples=settings.temple_sweep, band=band,
                      main=trace["positions"], part_depth=settings.crown_part_depth)
    def blocked(paths):
        flags = np.zeros(len(paths), bool)
        for collider in obstacles:
            if collider:
                flags |= collider.crossings(paths)
        return flags

    bridge = splice_roots(crown, trace["positions"], layout.radius,
                          settings.crown_blend, settings.seed+33, blocked if any(obstacles) else None,
                          softness=settings.crown_softness, part_depth=settings.crown_part_depth)
    trace["crown_bridge"] = np.zeros(settings.n_strands+count, np.int32)
    if bridge is not None:
        trace["crown_bridge"][settings.n_strands+bridge[0]] = 1
    trace["crown_support"] = crown["support"]
    trace["crown_coord"] = np.pad(crown["local"].astype("f"),
                                  ((settings.n_strands, 0), (0, 0), (0, 0)))
    for key, index in zip(("edge_a", "edge_b", "face_c"), crown["ids"]):
        trace[key] = np.pad(trace[key], ((0, count), (0, 0)), constant_values=index)
    for key in ("edge_t", "face_t"):
        trace[key] = np.pad(trace[key], ((0, count), (0, 0)))
    trace["regions"] = np.pad(trace["regions"], (0, count), constant_values=CROWN)
    trace["is_flyaway"] = np.pad(trace["is_flyaway"], (0, count))
    trace["card_ids"] = np.pad(trace["card_ids"], (0, count), constant_values=-1)
    if "strand_uvs" in trace:
        trace["strand_uvs"] = np.pad(trace["strand_uvs"], ((0, count), (0, 0), (0, 0)),
                                     constant_values=-1)
    if "strand_colors" in trace:
        base_color = sample_crown_color(crown["positions"], trace["positions"], trace["strand_colors"],
                                        crown["radii"], layout.radius, strength=settings.crown_color_match)
        color = base_color * crown["tone"][..., None]
        if bridge is not None:
            dest, take = bridge
            blend = np.linspace(0., .88, steps)[None,:,None]
            samples = trace["strand_colors"][take, :max(2,steps//5)].mean(1)
            color[dest] = color[dest]*(1-blend) + samples[:,None]*blend
        trace["strand_colors"] = np.concatenate([trace["strand_colors"], color])
    trace["positions"] = np.concatenate([trace["positions"], crown["positions"]])
    trace["tone"] = np.concatenate([trace["tone"], crown["tone"]])
    trace["strand_radii"] = np.concatenate([trace["strand_radii"],
                                            .00044 * settings.root_radius_mm * crown["width"]])


def _nearby_braid_color(paths, positions, colors, center, rotation):
    """Give each guide equal weight, regardless of its control point density."""
    # Bound the search cost for dense grooms and sample the entire shaft.
    knots = np.linspace(0, positions.shape[1]-1, min(9, positions.shape[1]), dtype=int)
    main = (positions[:, knots] - center) @ rotation
    nearest = []
    k = min(8, len(main))
    for path in paths:
        for waypoint in resample(path, 17):
            delta = main - waypoint
            distance_sq = np.einsum("ijk,ijk->ij", delta, delta).min(axis=1)
            nearest.extend(np.argpartition(distance_sq, k-1)[:k])
    return np.median(colors[nearest], axis=(0, 1))


def _create_braid(parent, source, layout, center, rotation, trace, settings, collection, name,
                  *, texture=None, card_mat_map=None, obstacles=()):
    guides = None
    if settings.braid_mode == "CURVE":
        guides = read_guides(settings.braid_object, center, rotation)
    width = settings.braid_width*layout.radius
    paths = braid_paths(layout, settings.braid_mode, guides, width, .001*settings.braid_outset)
    if not paths:
        return 0
    surface = settings.braid_bind_mode == "SURFACE"
    woven = weave(paths, width=width, pitch=settings.braid_pitch*layout.radius,
                  per_path=settings.braid_strands, seed=settings.seed+73, head_radius=layout.radius,
                  variation=settings.braid_variation, end_stagger=settings.braid_taper_stagger,
                  return_spines=surface)
    p = woven["positions"]
    if settings.braid_mode == "AUTO":
        ease_crossovers(p)
    n, steps = p.shape[:2]
    if guides and settings.braid_taper_stagger:
        # Keep the authored attachment close to its guide while preserving
        # individual root stagger. Fade the correction over the tapered end.
        root_weight = settings.braid_taper_stagger * (1. - smooth(np.linspace(0., 1., steps) / .14))
        for plait, guide in zip(p.reshape(len(paths), -1, steps, 3), paths):
            correction = guide[0] - plait[:, 0].mean(0)
            plait += root_weight[:, None] * correction
    result = dict(positions=p @ rotation.T+center, strand_radii=.00052*settings.root_radius_mm*woven["width"],
                  card_ids=np.full(n, -1), is_flyaway=np.zeros(n, bool))
    if surface:
        binding = bind_braid_spines(woven["spines"], layout.main + layout.cap)
        path_id = woven["path_id"]
    else:
        ids, support = _supports(layout)
        local = np.ascontiguousarray((p-support[0]) @ frame(support).T, dtype=np.float32)
        result.update(crown_coord=local, crown_support=support)
    if "strand_colors" in trace:
        global_rgb = np.median(trace["strand_colors"][:settings.n_strands:8], axis=(0, 1))
        braid_base = global_rgb
        match = settings.crown_color_match
        if match > 0.:
            cards = band_cards(layout) if settings.braid_mode == "AUTO" else []

            def local_color(card, guides):
                if card is None or card.uvs is None or texture is None:
                    return _nearby_braid_color(guides, trace["positions"][:settings.n_strands],
                                               trace["strand_colors"][:settings.n_strands], center, rotation)
                rgb = sample_card_textures(texture, np.full(len(card.uvs), card.island_id, np.int32),
                                           card_mat_map or {card.island_id: card.material_index}, card.uvs)
                visible = rgb.max(axis=1) > .01
                return np.median(rgb[visible] if visible.any() else rgb, axis=0)

            if len(cards) == len(paths) > 1:
                # weave concatenates equal-sized plaits in guide order for both bindings.
                colors = [local_color(card, [path]) for card, path in zip(cards, paths)]
                local_rgb = np.repeat(colors, settings.braid_strands, axis=0)[:, None, :]
            else:
                local_rgb = local_color(cards[0] if len(cards) == 1 else None, paths)
            braid_base = global_rgb * (1. - match) + local_rgb * match
        result["strand_colors"] = braid_base * woven["tone"][..., None]
    obj = create_hair_curves_object(name+" • Braid", result, collection=collection)
    obj.parent = parent
    obj["c2s_plait"] = len(paths)
    obj["c2s_topology"] = parent["c2s_topology"]
    obj["c2s_steps"] = steps
    data = obj.data
    actual = None
    zeros = np.zeros((n, steps), np.float32)
    _write(data, "fuzz", zeros)
    _write(data, "hair_region", np.full(n, CROWN+1, np.int32), "CURVE")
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
        shift = project_volume((p - spine) @ rotation.T, *axes, maximum=max(.15, 4. * width))
        for i, key in enumerate(("lift", "drift", "ext")):
            _write(data, key, shift[..., i])
        data.update_tag()
        actual = _evaluated(obj)
        # Reject collapsed frames instead of silently flattening whole plies.
        if np.linalg.norm(actual - result["positions"], axis=2).max() > .0005:
            raise ValueError("Cannot reconstruct braid within 0.5 mm. Move the guide closer to continuous cards.")
        obj["c2s_braid_bind"] = "SURFACE"
        root = spine[:, 0] @ rotation.T + center
        obj["c2s_braid_max_root_offset"] = float(np.linalg.norm(actual[:, 0] - root, axis=1).max())
    else:
        for key, index in zip(("edge_a", "edge_b", "face_c"), ids):
            _write(data, key, np.full((n, steps), index, np.int32))
        for key in ("edge_t", "face_t"):
            _write(data, key, zeros)
        data.attributes.new("is_crown", "BOOLEAN", "CURVE").data.foreach_set("value", np.ones(n,bool))
        data.attributes.new("crown_coord", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", local.ravel())
        attach_surface_follow(obj, source)
        if any(obstacles):
            actual = _evaluated(obj)
            if _clear_crown(obj, actual, result, 0, center, rotation, layout.radius, obstacles):
                actual = _evaluated(obj)
    _audit_live(obj, points=actual)
    if actual is not None:
        data.attributes["position"].data.foreach_set("vector", actual.ravel())
        data.update_tag()
    return n


def generate_live(source, layout, center, rotation, texture, settings, collection, name):
    start = time.perf_counter()
    check_source(source)
    obstacles = colliders(settings, source, center, rotation)
    skull = layout.radius if layout.full_head and settings.smart_filter else 0.
    root_filter = None
    if obstacles[0]:
        root_filter = lambda paths: obstacles[0].open_roots(paths, skull)
    weights = None
    if settings.region_density:
        weights = (settings.density_back, settings.density_front,
                   settings.density_side, settings.density_accent)
    trace = trace_regions(
        layout, texture, count=settings.n_strands, steps=settings.points_per_strand,
        seed=settings.seed, min_length=settings.min_lock_length_mm * .001,
        axis=settings.flow_axis if settings.flow_axis != "FIELD" else "AUTO",
        weights=weights, reverse=settings.reverse_flow, threshold=settings.accent_threshold,
        smart=settings.smart_filter, root_filter=root_filter)
    points = trace["positions"]
    locks, layers, radii, fuzz = _style(points, settings, head_radius=layout.radius if layout.full_head else .105)
    if layout.full_head and settings.region_density:
        # Compensate for density in fine fringe and temple regions.
        radii *= np.take([.91, .54, .77, .78], trace["regions"])[:, None]
    if layout.full_head and settings.generate_crown:
        q = points / layout.radius
        up = np.clip((q[:, :, 2] - .56) / .54, 0., 1.)
        near = np.clip((1.48 - np.linalg.norm(q[:, :, :2], axis=2)) / .40, 0., 1.)
        damp = settings.crown_guard * up * up * (3-2*up) * near
        locks.offset[:] *= (1-damp[..., None])
        fuzz *= 1-damp
    trace["strand_radii"] = radii
    trace["is_flyaway"] = locks.wisps
    trace["tone"] = locks.tone
    card_mat_map = {c.island_id: c.material_index for c in layout.main + layout.cap}
    if texture is not None and "strand_uvs" in trace:
        trace["strand_colors"] = sample_card_textures(
            texture, trace["card_ids"], card_mat_map, trace["strand_uvs"]) * locks.tone[..., None]
    n_cards = len(np.unique(trace["card_ids"]))
    if layout.full_head and settings.generate_crown:
        _append_crown(trace, layout, settings, obstacles)
    trace["positions"] = (trace["positions"] @ rotation.T + center).astype("f")
    locks.offset[:] = locks.offset @ rotation.T
    obj = create_hair_curves_object(name, trace, collection=collection, replace_existing=False)
    try:
        audit = _bind(obj, source, trace, locks, layers, fuzz, settings, center, rotation, layout.radius, obstacles)
        braid = _create_braid(obj, source, layout, center, rotation, trace, settings, collection, name,
                              texture=texture, card_mat_map=card_mat_map, obstacles=obstacles)
        obj["c2s_braid"] = braid
        counts = np.bincount(trace["regions"], minlength=len(REGIONS))
        obj["c2s_region_counts"] = counts.tolist()
        obj["c2s_radius_mm"] = 1000 * layout.radius
        obj["c2s_filtered_cards"] = len(layout.excluded)
        distribution = " ".join(f"{key} {n}" for key, n in zip(REGIONS, counts))
        summary = (f"Next Gen {settings.n_strands:,} × {settings.points_per_strand} | "
                   f"{n_cards}/{len(layout.main)} cards | {distribution} | "
                   f"{int(locks.bundle_id.max())+1} locks | {int(locks.wisps.sum())} wisps | "
                   f"{int((layers >= 0).sum())} fringe | "
                   f"{obj.get('c2s_bridge', 0)} bridge | {obj.get('c2s_tail', 0)} gathered | {braid} braid | "
                   f"{obj.get('c2s_guided', 0)} guided | {obj.get('c2s_avoided', 0)} adjusted | "
                   f"{'UV color' if 'strand_colors' in trace else 'Fallback color'} | "
                   f"{audit} | {time.perf_counter()-start:.2f}s")
        if trace.get("skipped"):
            summary += " | No open paths: " + ", ".join(trace["skipped"])
        return obj, summary
    except Exception:
        remove_output(obj)
        raise
