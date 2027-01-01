"""Pure-NumPy and optional Blender mathutils spatial query helpers.

Provides angle-weighted triangle normals, barycentric interpolation, nearest-
neighbor point lookup, and exact triangle-mesh proximity queries with zero
third-party dependencies:
  - When running inside Blender (`HAS_MATHUTILS` is True), queries wrap
    Blender's C++ `mathutils.kdtree.KDTree` and `mathutils.bvhtree.BVHTree`
    in a Python loop over query points.
  - Outside Blender, chunked pure-NumPy fallbacks provide exact results for
    standalone scripts and unit tests while keeping peak memory bounded.
"""
from __future__ import annotations

import numpy as np

try:
    from mathutils import Vector as _BMVector
    from mathutils.bvhtree import BVHTree as _BVHTree
    from mathutils.kdtree import KDTree as _KDTree

    HAS_MATHUTILS = True
except ImportError:  # pragma: no cover - exercised outside Blender
    _BMVector = None
    _BVHTree = None
    _KDTree = None
    HAS_MATHUTILS = False


def compute_angle_weighted_normals(
    verts: np.ndarray, faces: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Compute unit face normals and Baerentzen-Aanaes angle-weighted vertex pseudonormals."""
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int32)
    a = v[f[:, 0]]
    b = v[f[:, 1]]
    c = v[f[:, 2]]
    fn = np.cross(b - a, c - a)
    fn_len = np.linalg.norm(fn, axis=1, keepdims=True)
    fn = fn / np.maximum(fn_len, 1e-12)

    vn = np.zeros_like(v)
    for i0, i1, i2 in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        e1 = v[f[:, i1]] - v[f[:, i0]]
        e2 = v[f[:, i2]] - v[f[:, i0]]
        e1 /= np.maximum(np.linalg.norm(e1, axis=1, keepdims=True), 1e-12)
        e2 /= np.maximum(np.linalg.norm(e2, axis=1, keepdims=True), 1e-12)
        ang = np.arccos(np.clip(np.sum(e1 * e2, axis=1), -1.0, 1.0))
        np.add.at(vn, f[:, i0], fn * ang[:, None])
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
    return fn, vn


def _barycentric_weights_batch(
    pts: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute clamped barycentric weights (u, v, w) for points on triangles (a, b, c)."""
    v0 = b - a
    v1 = c - a
    v2 = pts - a
    d00 = np.sum(v0 * v0, axis=1)
    d01 = np.sum(v0 * v1, axis=1)
    d11 = np.sum(v1 * v1, axis=1)
    d20 = np.sum(v2 * v0, axis=1)
    d21 = np.sum(v2 * v1, axis=1)
    denom = d00 * d11 - d01 * d01
    safe_denom = np.where(np.abs(denom) > 1e-16, denom, 1.0)
    v = np.where(np.abs(denom) > 1e-16, (d11 * d20 - d01 * d21) / safe_denom, 0.0)
    w = np.where(np.abs(denom) > 1e-16, (d00 * d21 - d01 * d20) / safe_denom, 0.0)
    u = 1.0 - v - w
    # Clamp numerical noise slightly outside [0, 1] and re-normalize
    u = np.clip(u, 0.0, 1.0)
    v = np.clip(v, 0.0, 1.0)
    w = np.clip(w, 0.0, 1.0)
    s = np.maximum(u + v + w, 1e-12)
    return u / s, v / s, w / s


def _closest_points_on_triangles_numpy(
    pts: np.ndarray, verts: np.ndarray, faces: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy exact closest point on triangle soup (Ericson Voronoi regions).

    Used when Blender's C++ `mathutils.bvhtree.BVHTree` is unavailable.
    Processes queries in bounded chunks of 256 points to limit peak memory.
    Returns (closest_pts [N, 3], distances [N], face_indices [N]).
    """
    a = verts[faces[:, 0]]  # [F, 3]
    b = verts[faces[:, 1]]
    c = verts[faces[:, 2]]
    ab = b - a
    ac = c - a

    n = len(pts)
    out_cp = np.empty((n, 3), dtype=np.float64)
    out_d = np.empty(n, dtype=np.float64)
    out_fid = np.empty(n, dtype=np.int32)

    chunk = 256
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        p = pts[start:end]  # [B, 3]
        # Broadcast [B, F, 3]
        ap = p[:, None, :] - a[None, :, :]
        d1 = np.sum(ab[None, :, :] * ap, axis=2)
        d2 = np.sum(ac[None, :, :] * ap, axis=2)

        bp = p[:, None, :] - b[None, :, :]
        d3 = np.sum(ab[None, :, :] * bp, axis=2)
        d4 = np.sum(ac[None, :, :] * bp, axis=2)

        cp_v = p[:, None, :] - c[None, :, :]
        d5 = np.sum(ab[None, :, :] * cp_v, axis=2)
        d6 = np.sum(ac[None, :, :] * cp_v, axis=2)

        vc = d1 * d4 - d3 * d2
        vb = d5 * d2 - d1 * d6
        va = d3 * d6 - d5 * d4

        # Start with interior barycentric projection
        denom_int = np.where(np.abs(va + vb + vc) > 1e-16, va + vb + vc, 1.0)
        v_int = vb / denom_int
        w_int = vc / denom_int
        cand = a[None, :, :] + ab[None, :, :] * v_int[:, :, None] + ac[None, :, :] * w_int[:, :, None]

        # Edge BC
        m_bc = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
        denom_bc = (d4 - d3) + (d5 - d6)
        w_bc = np.where(
            np.abs(denom_bc) > 1e-16, (d4 - d3) / np.where(np.abs(denom_bc) > 1e-16, denom_bc, 1.0), 0.0
        )
        cand = np.where(m_bc[:, :, None], b[None, :, :] + (c - b)[None, :, :] * w_bc[:, :, None], cand)

        # Edge CA
        m_ca = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
        denom_ca = d2 - d6
        w_ca = np.where(np.abs(denom_ca) > 1e-16, d2 / np.where(np.abs(denom_ca) > 1e-16, denom_ca, 1.0), 0.0)
        cand = np.where(m_ca[:, :, None], a[None, :, :] + ac[None, :, :] * w_ca[:, :, None], cand)

        # Edge AB
        m_ab = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
        denom_ab = d1 - d3
        v_ab = np.where(np.abs(denom_ab) > 1e-16, d1 / np.where(np.abs(denom_ab) > 1e-16, denom_ab, 1.0), 0.0)
        cand = np.where(m_ab[:, :, None], a[None, :, :] + ab[None, :, :] * v_ab[:, :, None], cand)

        # Vertex C
        m_c = (d6 >= 0.0) & (d5 <= d6)
        cand = np.where(m_c[:, :, None], c[None, :, :], cand)

        # Vertex B
        m_b = (d3 >= 0.0) & (d4 <= d3)
        cand = np.where(m_b[:, :, None], b[None, :, :], cand)

        # Vertex A
        m_a = (d1 <= 0.0) & (d2 <= 0.0)
        cand = np.where(m_a[:, :, None], a[None, :, :], cand)

        diff = p[:, None, :] - cand
        d2_all = np.sum(diff * diff, axis=2)  # [B, F]
        best_f = np.argmin(d2_all, axis=1)
        rows = np.arange(end - start)
        out_cp[start:end] = cand[rows, best_f]
        out_d[start:end] = np.sqrt(np.maximum(d2_all[rows, best_f], 0.0))
        out_fid[start:end] = best_f.astype(np.int32)

    return out_cp, out_d, out_fid


class PointCloudIndex:
    """Zero-dependency nearest-neighbor point index (`mathutils.kdtree` or NumPy).

    Uses Blender's C++ `mathutils.kdtree.KDTree` with per-query Python dispatch
    when available, otherwise chunked BLAS-backed squared-distance dot products.
    """

    def __init__(self, points: np.ndarray) -> None:
        self.points = np.ascontiguousarray(points, dtype=np.float64)
        self._kd = None
        if HAS_MATHUTILS and len(self.points) > 0:
            kd = _KDTree(len(self.points))
            for i, p in enumerate(self.points):
                kd.insert((float(p[0]), float(p[1]), float(p[2])), i)
            kd.balance()
            self._kd = kd
            self._origin = np.zeros(3, dtype=np.float64)
            self._pts_centered = self.points
            self._pts_norm2 = np.empty(0, dtype=np.float64)
        elif len(self.points) > 0:
            # Shift by cloud mean to limit catastrophic cancellation in ||q||^2 + ||p||^2 - 2 q.p.
            self._origin = self.points.mean(axis=0)
            self._pts_centered = np.ascontiguousarray(self.points - self._origin, dtype=np.float64)
            self._pts_norm2 = np.sum(self._pts_centered * self._pts_centered, axis=1)
        else:
            self._origin = np.zeros(3, dtype=np.float64)
            self._pts_centered = np.empty((0, 3), dtype=np.float64)
            self._pts_norm2 = np.empty(0, dtype=np.float64)

    def query_distances(self, query_pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (distances [N], indices [N]) to nearest point in cloud."""
        q = np.asarray(query_pts, dtype=np.float64)
        n = len(q)
        if n == 0 or len(self.points) == 0:
            return np.zeros(n, dtype=np.float64), np.zeros(n, dtype=np.int32)

        if self._kd is not None:
            kd = self._kd
            dists = np.empty(n, dtype=np.float64)
            idxs = np.empty(n, dtype=np.int32)
            find = kd.find
            for i, row in enumerate(q):
                _, idx, dist = find((float(row[0]), float(row[1]), float(row[2])))
                dists[i] = dist
                idxs[i] = idx
            return dists, idxs

        # Pure-NumPy chunked squared-norm dot product: ||q||^2 + ||p||^2 - 2 q @ p.T
        dists = np.empty(n, dtype=np.float64)
        idxs = np.empty(n, dtype=np.int32)
        p_t = self._pts_centered.T
        p_norm2 = self._pts_norm2
        origin = self._origin
        chunk = 512
        for start in range(0, n, chunk):
            end = min(start + chunk, n)
            qc = q[start:end] - origin
            q_norm2 = np.sum(qc * qc, axis=1)
            d2 = q_norm2[:, None] + p_norm2[None, :] - 2.0 * (qc @ p_t)
            np.maximum(d2, 0.0, out=d2)
            bi = np.argmin(d2, axis=1)
            idxs[start:end] = bi.astype(np.int32)
            dists[start:end] = np.sqrt(d2[np.arange(end - start), bi])
        return dists, idxs


class TriangleMeshQuery:
    """Exact triangle-mesh proximity, signed-distance, and barycentric UV query.

    Uses Blender's C++ `mathutils.bvhtree.BVHTree` (per-query Python loop over
    `find_nearest`) when available, with a chunked pure-NumPy Voronoi-region
    fallback for headless execution and unit tests.
    """

    def __init__(self, verts: np.ndarray, faces: np.ndarray) -> None:
        self.verts = np.ascontiguousarray(verts, dtype=np.float64)
        self.faces = np.ascontiguousarray(faces, dtype=np.int32)
        self.face_nrm, self.vert_nrm = compute_angle_weighted_normals(self.verts, self.faces)
        self.bounds_min = self.verts.min(axis=0) if len(self.verts) else np.zeros(3)
        self.bounds_max = self.verts.max(axis=0) if len(self.verts) else np.zeros(3)

        self._bvh = None
        if HAS_MATHUTILS and len(self.faces) > 0:
            v_list = [(float(p[0]), float(p[1]), float(p[2])) for p in self.verts]
            f_list = [(int(t[0]), int(t[1]), int(t[2])) for t in self.faces]
            self._bvh = _BVHTree.FromPolygons(v_list, f_list, all_triangles=True)

    def _find_nearest(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Dispatch nearest-triangle query to BVHTree loop or chunked NumPy fallback."""
        if self._bvh is None:
            return _closest_points_on_triangles_numpy(q, self.verts, self.faces)
        n = len(q)
        find_nearest = self._bvh.find_nearest
        cp = np.empty((n, 3), dtype=np.float64)
        dists = np.empty(n, dtype=np.float64)
        fids = np.empty(n, dtype=np.int32)
        for i, row in enumerate(q):
            loc, _nrm, idx, dist = find_nearest((float(row[0]), float(row[1]), float(row[2])))
            cp[i, 0], cp[i, 1], cp[i, 2] = loc[0], loc[1], loc[2]
            dists[i] = dist
            fids[i] = idx
        return cp, dists, fids

    def nearest_surface(
        self, query_pts: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (closest_pts [N,3], signed_dists [N] (outside>0), normals [N,3], face_ids [N])."""
        q = np.asarray(query_pts, dtype=np.float64)
        n = len(q)
        if n == 0 or len(self.faces) == 0:
            return (
                np.zeros((n, 3), dtype=np.float64),
                np.zeros(n, dtype=np.float64),
                np.tile(np.array([[0.0, 0.0, 1.0]]), (n, 1)),
                np.zeros(n, dtype=np.int32),
            )

        cp, dists, fids = self._find_nearest(q)

        # Compute exact Baerentzen-Aanaes angle-weighted pseudonormal via barycentric weights
        tri = self.faces[fids]
        a, b, c = self.verts[tri[:, 0]], self.verts[tri[:, 1]], self.verts[tri[:, 2]]
        u, v, w = _barycentric_weights_batch(cp, a, b, c)

        eps = 1e-4
        interior = (u > eps) & (v > eps) & (w > eps)
        interp_vn = (
            u[:, None] * self.vert_nrm[tri[:, 0]]
            + v[:, None] * self.vert_nrm[tri[:, 1]]
            + w[:, None] * self.vert_nrm[tri[:, 2]]
        )
        vn_len = np.linalg.norm(interp_vn, axis=1, keepdims=True)
        interp_vn = np.where(vn_len > 1e-12, interp_vn / np.maximum(vn_len, 1e-12), self.face_nrm[fids])
        nrm = np.where(interior[:, None], self.face_nrm[fids], interp_vn)

        dot = np.sum((q - cp) * nrm, axis=1)
        signed_d = np.where(dot >= 0.0, dists, -dists)
        return cp, signed_d, nrm, fids

    def sample_barycentric_uvs(self, query_pts: np.ndarray, vert_uvs: np.ndarray) -> np.ndarray:
        """Project query points onto closest triangles and interpolate exact UVs."""
        q = np.asarray(query_pts, dtype=np.float64)
        n = len(q)
        if n == 0 or len(self.faces) == 0:
            return np.zeros((n, 2), dtype=np.float32)

        cp, _d, fids = self._find_nearest(q)
        tri = self.faces[fids]
        u, v, w = _barycentric_weights_batch(
            cp, self.verts[tri[:, 0]], self.verts[tri[:, 1]], self.verts[tri[:, 2]]
        )
        uv_arr = np.asarray(vert_uvs, dtype=np.float64)
        uv_out = (
            u[:, None] * uv_arr[tri[:, 0]]
            + v[:, None] * uv_arr[tri[:, 1]]
            + w[:, None] * uv_arr[tri[:, 2]]
        )
        return uv_out.astype(np.float32)
