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


def _transform_vectors(vectors: np.ndarray, linear: np.ndarray) -> np.ndarray:
    """Batch vectors @ linear.T with mathutils' float products and double sums."""
    return (vectors[:, None, :] * linear).sum(axis=2, dtype=np.float64)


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
        mat = np.asarray(mat_world, dtype=np.float32)
        mat_nrm = np.asarray(mat_world.to_3x3().inverted_safe().transposed(), dtype=np.float32)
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

        v_co = np.empty((len(mesh.vertices), 3), np.float32)
        v_nrm = np.empty_like(v_co)
        p_nrm = np.empty((len(mesh.polygons), 3), np.float32)
        loop_v = np.empty(len(mesh.loops), np.int32)
        mesh.vertices.foreach_get("co", v_co.ravel())
        mesh.vertices.foreach_get("normal", v_nrm.ravel())
        mesh.polygons.foreach_get("normal", p_nrm.ravel())
        mesh.loops.foreach_get("vertex_index", loop_v)

        mesh.calc_loop_triangles()
        triangles = mesh.loop_triangles
        tri_loops = np.empty((len(triangles), 3), np.int32)
        tri_polys = np.empty(len(triangles), np.int32)
        tri_mats = np.empty_like(tri_polys)
        triangles.foreach_get("loops", tri_loops.ravel())
        triangles.foreach_get("polygon_index", tri_polys)
        triangles.foreach_get("material_index", tri_mats)

        flat_loops = tri_loops.ravel()
        flat_vi = loop_v[flat_loops]
        keys: np.ndarray = flat_vi
        if uv_data is not None:
            loop_uvs = np.empty((len(mesh.loops), 2), np.float32)
            uv_data.foreach_get("uv", loop_uvs.ravel())
            # Scale in double precision to match Python round near half steps.
            quantized = np.rint(loop_uvs.astype(np.float64) * 10000.0)[flat_loops]
            if not np.isfinite(quantized).all():
                # Raise the same ValueError or OverflowError as scalar round.
                round(float(quantized[~np.isfinite(quantized)][0]))
            if np.any(np.abs(quantized) >= 2**63):
                # Preserve distinct huge UVs without overflowing the integer key.
                quantized[quantized == 0.] = 0.  # canonicalize signed zero
                quantized = quantized.view(np.int64)
            uv_keys = np.empty(len(flat_vi), dtype=[("vi", np.int32), ("u", np.int64), ("v", np.int64)])
            uv_keys["vi"] = flat_vi
            uv_keys["u"], uv_keys["v"] = quantized.T
            # Packed integer records can be compared as bytes without field dispatch.
            keys = uv_keys.view(np.void)

        # Restore traversal order, including the first UV and polygon at each seam.
        _, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
        order = np.argsort(first)
        first = first[order]
        remap = np.empty(len(order), np.int32)
        remap[order] = np.arange(len(order), dtype=np.int32)
        tris = remap[inverse].reshape(-1, 3)
        if flip_winding:
            tris = tris[:, [0, 2, 1]]
        source_indices = flat_vi[first]
        verts_w = (_transform_vectors(v_co[source_indices], mat[:3, :3]) + mat[:3, 3]).astype(np.float32)
        vn_local = v_nrm[source_indices]
        fallback = ~(np.linalg.norm(vn_local.astype(np.float64), axis=1) > 1.e-6)
        vn_local[fallback] = p_nrm[tri_polys[first[fallback] // 3]]
        normals = _transform_vectors(vn_local, mat_nrm).astype(np.float32)
        # Vector.normalized() checks squared length, then rounds before reciprocal.
        length_sq = np.square(normals, dtype=np.float64).sum(axis=1)
        valid = length_sq > 1.e-35
        lengths = np.sqrt(length_sq).astype(np.float32)
        normals *= np.divide(1., lengths, out=np.zeros_like(lengths), where=valid)[:, None]
        normals[~valid] = 0.

        return {
            "source_indices": source_indices,
            "flow": flow[source_indices] if flow is not None else None,
            "vertices": verts_w,
            "normals": normals,
            "uvs": loop_uvs[flat_loops[first]] if uv_data is not None else None,
            "faces": tris,
            "mat_indices": tri_mats,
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

        co_flat = np.empty(n_v * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", co_flat)
        co = co_flat.reshape(n_v, 3).astype(np.float64)

        mat = np.asarray(obj.matrix_world, dtype=np.float64)
        verts_w = (co @ mat[:3, :3].T) + mat[:3, 3]

        mesh.calc_loop_triangles()
        n_t = len(mesh.loop_triangles)
        if n_t == 0:
            return None
        tris_flat = np.empty(n_t * 3, dtype=np.int32)
        mesh.loop_triangles.foreach_get("vertices", tris_flat)
        tris = tris_flat.reshape(n_t, 3)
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
