"""Bind a groom to the evaluated cards once and audit the actual GN result."""
from __future__ import annotations

import hashlib
import time

import bpy
import numpy as np

from ..core.color_sampling import bilinear_sample_image
from ..core.fringe_layers import FringeLayers, layer_fringe
from ..core.isoline import trace_isolines
from ..core.strand_volume import StrandVolume, project_volume, volume_offsets
from .curves_builder import create_hair_curves_object, remove_output
from .surface_follow import attach_surface_follow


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
    lengths = np.linalg.norm(segments, axis=2)
    tangent = segments / np.maximum(lengths[..., None], 1.e-10)
    cosine = np.sum(tangent[:, 1:] * tangent[:, :-1], axis=2)
    return lengths.min(1), cosine.min(1)


def audit_live(obj):
    """Recompute root anchors independently on the current evaluated source."""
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
    points = _evaluated(obj)
    if points.shape[:2] != (len(roots), obj["c2s_steps"]):
        raise ValueError("Evaluated curves no longer match bind topology.")
    error = float(np.linalg.norm(points[:, 0] - expected, axis=1).max() * 1000)
    shortest, cosine = _quality(points)
    bends = int((cosine < 0).sum())
    if error > .005 or bends or shortest.min() < .00001:
        raise ValueError(f"Check bind pose: root error {error:.4f} mm, {bends} folded strands, "
                         f"shortest segment {shortest.min() * 1000:.4f} mm.")
    return f"root error {error:.4f} mm | 0 folds | min segment {shortest.min() * 1000:.3f} mm"


def _style(points, settings):
    recipe = StrandVolume(
        bundle_size=settings.bundle_size, seed=settings.seed, sweep=settings.sweep,
        spread=settings.spread, clump=settings.volume_clump, stagger=settings.stagger,
        contrast=settings.contrast, radius_scale=settings.radius_scale, max_shift_mm=settings.max_shift_mm,
        wisp_fraction=settings.wisp_fraction, undercoat=settings.undercoat, flyaway_scale=settings.flyaway_scale,
    )
    layers = np.full(len(points), -1, np.int32)
    if settings.fringe_layers:
        x, y, z = (v * .001 for v in (settings.fringe_width_mm, settings.fringe_front_mm,
                                      settings.fringe_height_mm))
        fringe = FringeLayers((-x, -1., -z), (x, -y, z), seed=settings.seed)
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


def _bind(obj, source, trace, locks, layers, fuzz, settings):
    data = obj.data
    for name in ("edge_a", "edge_b", "face_c", "edge_t", "face_t"):
        _write(data, name, trace[name])
    _write(data, "bundle_id", locks.bundle_id, "CURVE")
    _write(data, "fringe_layer", layers, "CURVE")
    _write(data, "fuzz", fuzz)
    if "strand_colors" not in trace:
        _write(data, "hair_tone", locks.tone)
    for name in ("lift", "drift", "ext"):
        _write(data, name, np.zeros_like(trace["edge_t"]))
    axes = attach_surface_follow(obj, source)
    base = _evaluated(obj)
    if np.max(np.abs(base[:, 0] - trace["positions"][:, 0])) > 5.e-6:
        raise ValueError("Surface Follow source differs from traced cards. Check modifiers and transforms.")
    shift = project_volume(locks.offset, *axes, maximum=settings.max_shift_mm * .001)
    del axes
    # Limit only the offending locks, using the smoothed geometry Blender will render.
    for attempt in range(6):
        for i, name in enumerate(("lift", "drift", "ext")):
            _write(data, name, shift[..., i])
        data.update_tag()
        actual = _evaluated(obj)
        shortest, cosine = _quality(actual)
        bad = (cosine < .35) | (shortest < .00003)
        if not bad.any():
            break
        shift[bad] *= .5 if attempt < 4 else 0.
    if not np.array_equal(actual[:, 0], base[:, 0]):
        raise ValueError("Volume displaced the root anchors.")
    # A useful rest preview remains even if the modifier is disabled.
    data.attributes["position"].data.foreach_set("vector", actual.ravel())
    data.update_tag()
    obj["c2s_steps"] = settings.points_per_strand
    obj["c2s_topology"] = _topology(source.evaluated_get(bpy.context.evaluated_depsgraph_get()).data)
    return audit_live(obj)


def generate_live(source, cards, center, texture, settings, collection, name):
    start = time.perf_counter()
    check_source(source)
    trace = trace_isolines(
        cards, center, count=settings.n_strands, steps=settings.points_per_strand, seed=settings.seed,
        min_length=settings.min_lock_length_mm * .001,
        axis=settings.flow_axis if settings.flow_axis != "FIELD" else "AUTO", reverse=settings.reverse_flow)
    locks, layers, radii, fuzz = _style(trace["positions"] - center, settings)
    trace["strand_radii"] = radii
    trace["is_flyaway"] = locks.wisps
    if texture is not None and "strand_uvs" in trace:
        trace["strand_colors"] = bilinear_sample_image(texture, trace["strand_uvs"]) * locks.tone[..., None]
    obj = create_hair_curves_object(name, trace, collection=collection, replace_existing=False)
    try:
        audit = _bind(obj, source, trace, locks, layers, fuzz, settings)
        axes = ", ".join(f"{key} {value}" for key, value in trace["axes"].items())
        summary = (f"Next Gen {settings.n_strands:,} × {settings.points_per_strand} | "
                   f"{len(np.unique(trace['card_ids']))}/{len(cards)} cards | "
                   f"{axes} | "
                   f"{int(locks.bundle_id.max())+1} locks | {int(locks.wisps.sum())} wisps | "
                   f"{int((layers >= 0).sum())} fringe | "
                   f"{'UV color' if 'strand_colors' in trace else 'Fallback color'} | "
                   f"{audit} | {time.perf_counter()-start:.2f}s")
        return obj, summary
    except Exception:
        remove_output(obj)
        raise
