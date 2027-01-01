"""Live groom topology validation, attribute IO, volume screening, and auditing."""
from __future__ import annotations

from collections.abc import Callable
import hashlib
from typing import Any

import bpy
import numpy as np

from ..core.crown import frame
from ..core.regions import CROWN


def _topology(mesh: bpy.types.Mesh) -> str:
    indices = np.empty(len(mesh.loops), np.int32)
    mesh.loops.foreach_get("vertex_index", indices)
    return f"{len(mesh.vertices)}:{len(mesh.polygons)}:{hashlib.sha256(indices.tobytes()).hexdigest()}"


def check_source(source: bpy.types.Object | None) -> None:
    if source is None or source.type != "MESH":
        raise ValueError("Missing Hair Cards mesh. Reassign it in Surface Follow.")
    for mod in source.modifiers:
        if (
            mod.type in {"SUBSURF", "MULTIRES"}
            and mod.show_viewport
            and mod.show_render
            and mod.levels != mod.render_levels
        ):
            raise ValueError(f"Match viewport and render levels on '{mod.name}' before binding.")
        if mod.show_viewport != mod.show_render and mod.type in {
            "SUBSURF", "MULTIRES", "NODES", "DECIMATE", "ARRAY", "MIRROR", "SOLIDIFY", "REMESH", "WELD",
        }:
            raise ValueError(f"Match viewport and render visibility on '{mod.name}' before binding.")


def _read(data: bpy.types.Curves, key: str, width: int = 1) -> np.ndarray:
    attr = data.attributes[key]
    result = np.empty(len(attr.data) * width, np.int32 if attr.data_type == "INT" else np.float32)
    attr.data.foreach_get("vector" if width > 1 else "value", result)
    return result.reshape(-1, width) if width > 1 else result


def _write(data: bpy.types.Curves, key: str, values: np.ndarray, domain: str = "POINT") -> None:
    integer = values.dtype.kind in "iu"
    attr = data.attributes.get(key) or data.attributes.new(key, "INT" if integer else "FLOAT", domain)
    target = np.ascontiguousarray(values, dtype=np.int32 if integer else np.float32).ravel()
    attr.data.foreach_set("value", target)


def _evaluated(obj: bpy.types.Object) -> np.ndarray:
    data = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    points = _read(data, "position", 3).reshape(len(data.curves), -1, 3)
    if not np.isfinite(points).all():
        raise ValueError("Non-finite evaluated coordinates. Check the source mesh.")
    return points


def _quality(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    segments = np.diff(points, axis=1)
    lengths = np.sqrt(np.einsum("ijk,ijk->ij", segments, segments))
    segments /= np.maximum(lengths[..., None], 1.0e-10)
    cosine = np.einsum("ijk,ijk->ij", segments[:, 1:], segments[:, :-1])
    return lengths.min(1), cosine.min(1)


def _polish_volume(base: np.ndarray, offset: np.ndarray) -> np.ndarray:
    """Mirror Surface Follow's open-curve Blur Attribute and endpoint selection."""
    p = base + offset
    w = 0.42
    for _ in range(2):
        # Blender weights the point by 1 and each available neighbour by w.
        q = np.empty_like(p)
        q[:, 1:-1] = (p[:, 1:-1] + w * (p[:, :-2] + p[:, 2:])) / (1 + 2 * w)
        q[:, 0] = (p[:, 0] + w * p[:, 1]) / (1 + w)
        q[:, -1] = (p[:, -1] + w * p[:, -2]) / (1 + w)
        p = q
    # Set Position excludes roots only after both iterations.
    p[:, 0] = base[:, 0]
    return p


def _bad_volume(points: np.ndarray) -> np.ndarray:
    shortest, cosine = _quality(points)
    return (cosine < 0.35) | (shortest < 0.00003)


def _prescreen_volume(base_main: np.ndarray, shift_main: np.ndarray, axes_main: list[np.ndarray]) -> None:
    """Attenuate in place, revisiting only strands that failed the previous pass."""
    offset = shift_main[..., :1] * axes_main[0]
    for i in (1, 2):
        offset += shift_main[..., i:i + 1] * axes_main[i]
    rows = np.arange(len(base_main))
    base = base_main
    for attempt in range(6):
        bad = _bad_volume(_polish_volume(base, offset))
        if not bad.any():
            break
        rows = rows[bad]
        factor = 0.5 if attempt < 4 else 0.0
        shift_main[rows] *= factor
        base = base_main[rows]
        offset = offset[bad] * factor


def audit_live(obj: bpy.types.Object | None, *, metrics: bool = False) -> str | tuple[str, float, float]:
    """Recompute root anchors independently on the current evaluated source."""
    return _audit_live(obj, metrics=metrics)


def _audit_live(
    obj: bpy.types.Object | None,
    *,
    metrics: bool = False,
    points: np.ndarray | None = None,
    evaluate_fn: Callable[[Any], np.ndarray] | None = None,
) -> str | tuple[str, float, float]:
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
        basis = frame(np.stack((a[anchor], b[anchor], c[anchor])))
        coord = _read(data, "crown_coord", 3)[roots[crown]]
        expected[crown] = a[anchor] + coord @ basis
    if points is None:
        points = (evaluate_fn or _evaluated)(obj)
    if points.shape[:2] != (len(roots), obj["c2s_steps"]):
        raise ValueError("Evaluated curves no longer match bind topology.")
    delta = points[:, 0] - expected
    error = float(np.linalg.norm(delta, axis=1).max() * 1000)
    label = "root error"
    tolerance = 0.005
    if obj.get("c2s_plait") and "crown_coord" not in data.attributes:
        # All fibres of a path share one live frame. Fit its linear part
        # without a translation so root stagger cannot bias the spine check.
        label = "spine track error"
        tolerance = 2.0
        error = max(0.0, error - 1000 * obj["c2s_braid_max_root_offset"])
        paths = (
            _read(data, "braid_path") if "braid_path" in data.attributes else np.zeros(len(roots), np.int32)
        )
        local = np.column_stack([_read(data, k)[roots] for k in ("lift", "drift", "ext")])
        for pid in np.unique(paths):
            mask = paths == pid
            offsets_p, observed = local[mask], delta[mask]
            basis = np.linalg.lstsq(offsets_p, observed, rcond=None)[0]
            residual = np.linalg.norm(observed - offsets_p @ basis, axis=1)
            error = max(error, float(residual.max() * 1000))
    shortest, cosine = _quality(points)
    bends = int((cosine < 0).sum())
    if error > tolerance or bends or shortest.min() < 0.00001:
        raise ValueError(
            f"Check bind pose: {label} {error:.4f} mm, {bends} folded strands, "
            f"shortest segment {shortest.min() * 1000:.4f} mm."
        )
    if metrics:
        return label, error, float(shortest.min() * 1000)
    return f"{label} {error:.4f} mm | 0 folds | min segment {shortest.min() * 1000:.3f} mm"
