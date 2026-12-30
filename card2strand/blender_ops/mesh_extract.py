"""Extract triangulated hair cards, scalp, and collider meshes from Blender objects."""
from __future__ import annotations

from typing import Any

import bpy
import numpy as np


def _acquire_mesh(obj: bpy.types.Object, use_evaluated: bool = True) -> tuple[bpy.types.Mesh, Any | None]:
    """Return a mesh data-block and an optional owner object to clear via `to_mesh_clear()`."""
    if use_evaluated:
        depsgraph = bpy.context.evaluated_depsgraph_get()
        eval_obj = obj.evaluated_get(depsgraph)
        mesh = eval_obj.to_mesh()
        return mesh, eval_obj
    return obj.data, None


def extract_hair_mesh_world(
    obj: bpy.types.Object,
    *,
    uv_layer_name: str = "",
    flow_attribute: str = "",
    use_evaluated: bool = True,
) -> dict[str, Any]:
    """Extract triangulated world-space vertices, normals, UVs, and material indices.

    Splits vertices per unique `(vertex_index, quantized_uv)` so UV island seams remain
    strictly disconnected for island classification while preserving smooth shading normals.
    """
    if obj is None or obj.type != "MESH":
        raise ValueError("Source hair object must be a valid MESH object.")

    mesh, eval_owner = _acquire_mesh(obj, use_evaluated=use_evaluated)
    try:
        mat_world = (eval_owner or obj).matrix_world
        mat_nrm = mat_world.to_3x3().inverted_safe().transposed()
        # Reflections reverse winding, while inverse-transpose normals stay outward.
        flip_winding = mat_world.determinant() < 0.0

        if not mesh.polygons:
            raise ValueError("Source mesh has no faces.")
        if uv_layer_name and uv_layer_name not in mesh.uv_layers:
            raise ValueError(f"UV map '{uv_layer_name}' was not found.")
        flow = None
        if flow_attribute:
            attribute = mesh.attributes.get(flow_attribute)
            if not attribute or attribute.data_type != "FLOAT" or attribute.domain != "POINT":
                raise ValueError(f"Expected a Float point attribute named '{flow_attribute}'.")
            flow = np.empty(len(mesh.vertices), np.float32)
            attribute.data.foreach_get("value", flow)

        uv_layer = None
        if mesh.uv_layers:
            if uv_layer_name and uv_layer_name in mesh.uv_layers:
                uv_layer = mesh.uv_layers[uv_layer_name]
            else:
                uv_layer = mesh.uv_layers.active or mesh.uv_layers[0]
        uv_data = uv_layer.data if uv_layer is not None else None

        mesh.calc_loop_triangles()

        h_verts: list[tuple[float, float, float]] = []
        source_indices = []
        h_nrms: list[tuple[float, float, float]] = []
        h_uvs: list[tuple[float, float]] = []
        h_tris: list[tuple[int, int, int]] = []
        h_mats: list[int] = []
        key_map: dict[tuple[int, int, int], int] = {}

        loops = mesh.loops
        verts = mesh.vertices
        polys = mesh.polygons

        for tri in mesh.loop_triangles:
            p_nrm = polys[tri.polygon_index].normal
            corners: list[int] = []
            for li in tri.loops:
                vi = loops[li].vertex_index
                if uv_data is not None:
                    uv = uv_data[li].uv
                    key = (vi, int(round(uv.x * 10000.0)), int(round(uv.y * 10000.0)))
                else:
                    uv = None
                    key = (vi, 0, 0)

                idx = key_map.get(key)
                if idx is None:
                    idx = len(h_verts)
                    key_map[key] = idx
                    source_indices.append(vi)
                    v = verts[vi]
                    co_w = mat_world @ v.co
                    h_verts.append((co_w.x, co_w.y, co_w.z))
                    vn_local = v.normal if v.normal.length > 1e-6 else p_nrm
                    vn_w = (mat_nrm @ vn_local).normalized()
                    h_nrms.append((vn_w.x, vn_w.y, vn_w.z))
                    if uv is not None:
                        h_uvs.append((uv.x, uv.y))
                corners.append(idx)

            if flip_winding:
                h_tris.append((corners[0], corners[2], corners[1]))
            else:
                h_tris.append((corners[0], corners[1], corners[2]))
            h_mats.append(int(tri.material_index))

        return {
            "source_indices": np.asarray(source_indices, dtype=np.int32),
            "flow": flow[source_indices] if flow is not None else None,
            "vertices": np.asarray(h_verts, dtype=np.float32),
            "normals": np.asarray(h_nrms, dtype=np.float32),
            "uvs": np.asarray(h_uvs, dtype=np.float32) if uv_data is not None else None,
            "faces": np.asarray(h_tris, dtype=np.int32),
            "mat_indices": np.asarray(h_mats, dtype=np.int32),
            "uv_layer_name": uv_layer.name if uv_layer is not None else "",
        }
    finally:
        if eval_owner is not None:
            eval_owner.to_mesh_clear()


def extract_simple_mesh_world(
    obj: bpy.types.Object | None,
    *,
    use_evaluated: bool = True,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Extract triangulated world-space `(vertices [V,3], faces [F,3])` from a Blender mesh."""
    if obj is None or obj.type != "MESH":
        return None

    mesh, eval_owner = _acquire_mesh(obj, use_evaluated=use_evaluated)
    try:
        n_v = len(mesh.vertices)
        if n_v == 0:
            return None

        co = np.empty(n_v * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", co)
        co = co.reshape(n_v, 3).astype(np.float64)

        mat = np.asarray(obj.matrix_world, dtype=np.float64)
        verts_w = (co @ mat[:3, :3].T) + mat[:3, 3]

        mesh.calc_loop_triangles()
        n_t = len(mesh.loop_triangles)
        if n_t == 0:
            return None
        tris = np.empty(n_t * 3, dtype=np.int32)
        mesh.loop_triangles.foreach_get("vertices", tris)
        tris = tris.reshape(n_t, 3)
        if np.linalg.det(mat[:3, :3]) < 0.0:
            tris[:, [1, 2]] = tris[:, [2, 1]]
        return verts_w.astype(np.float32), tris
    finally:
        if eval_owner is not None:
            eval_owner.to_mesh_clear()


def estimate_head_center_world(
    hair_verts: np.ndarray,
    *,
    scalp_mesh: tuple[np.ndarray, np.ndarray] | None = None,
    collider_mesh: tuple[np.ndarray, np.ndarray] | None = None,
    head_center_obj: bpy.types.Object | None = None,
) -> np.ndarray:
    """Estimate cranial center in world coordinates for outward-shell classification."""
    if head_center_obj is not None:
        loc = head_center_obj.matrix_world.translation
        return np.array([loc.x, loc.y, loc.z], dtype=np.float64)

    if collider_mesh is not None and len(collider_mesh[0]) > 0:
        pts = collider_mesh[0].astype(np.float64)
        # Upper 60% of head+neck collider approximates the cranial center well
        z_cut = float(np.percentile(pts[:, 2], 40))
        upper = pts[pts[:, 2] >= z_cut]
        if len(upper) >= 8:
            return upper.mean(axis=0)
        return pts.mean(axis=0)

    if scalp_mesh is not None and len(scalp_mesh[0]) > 0:
        pts = scalp_mesh[0].astype(np.float64)
        c = pts.mean(axis=0)
        # Scalp sits on top of skull -> shift slightly down into cranium interior
        z_span = float(pts[:, 2].max() - pts[:, 2].min())
        c[2] -= 0.35 * max(z_span, 0.06)
        return c

    # Fallback from hair bounds: cranial center sits near upper 72% height of hair mesh
    hv = np.asarray(hair_verts, dtype=np.float64)
    bmin = hv.min(axis=0)
    bmax = hv.max(axis=0)
    return np.array(
        [
            0.5 * (bmin[0] + bmax[0]),
            0.5 * (bmin[1] + bmax[1]),
            bmin[2] + 0.72 * (bmax[2] - bmin[2]),
        ],
        dtype=np.float64,
    )
