"""Pure-NumPy & optional mathutils geometry helpers for Card2Strand.

Zero third-party dependencies (no SciPy, Trimesh, or Numba required):
  - Iterative Union-Find connected components for UV-island extraction.
  - Quantized 3D seam-vertex pairing & outer/inner back-shell deduplication
    with sculpted lock thickness estimation.
  - Fast exact triangle-mesh proximity & angle-weighted pseudonormal SDF query
    backed by Blender's C++ `mathutils.bvhtree.BVHTree` when running inside
    Blender, with an exact pure-NumPy fallback for standalone unit testing.
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any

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


@dataclass
class CardMesh:
    """Single extracted hair-card island ready for volumetric strand generation."""

    name: str
    vertices: np.ndarray  # [V, 3] float32
    faces: np.ndarray  # [F, 3] int32
    uvs: np.ndarray | None = None  # [V, 2] float32 or None
    normals: np.ndarray | None = None  # [V, 3] float32 or None
    island_id: int = 0
    material_index: int = 0
    sculpted_thickness_m: float | None = None
    out_dot: float = 1.0
    length_m: float = 0.0
    width_m: float = 0.0
    # Map a split UV island back to the evaluated mesh used by Geometry Nodes.
    source_indices: np.ndarray | None = None
    flow: np.ndarray | None = None


def connected_components_from_faces(n_verts: int, faces: np.ndarray) -> tuple[int, np.ndarray]:
    """Find vertex connected components from triangle faces via iterative Union-Find."""
    parent = list(range(n_verts))
    rank = [0] * n_verts

    def _find(x: int) -> int:
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            nxt = parent[x]
            parent[x] = root
            x = nxt
        return root

    def _union(a: int, b: int) -> None:
        ra = _find(a)
        rb = _find(b)
        if ra == rb:
            return
        if rank[ra] < rank[rb]:
            parent[ra] = rb
        elif rank[ra] > rank[rb]:
            parent[rb] = ra
        else:
            parent[rb] = ra
            rank[ra] += 1

    faces_list = np.asarray(faces, dtype=np.int32).tolist()
    for row in faces_list:
        _union(row[0], row[1])
        _union(row[1], row[2])

    roots = np.asarray([_find(i) for i in range(n_verts)], dtype=np.int32)
    components, labels = np.unique(roots, return_inverse=True)
    return len(components), labels.astype(np.int32)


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

    Used only when Blender's C++ `mathutils.bvhtree.BVHTree` is unavailable.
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

    # Chunk queries to keep memory footprint tiny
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
        w_bc = np.where(
            np.abs((d4 - d3) + (d5 - d6)) > 1e-16,
            (d4 - d3) / np.where(np.abs((d4 - d3) + (d5 - d6)) > 1e-16, (d4 - d3) + (d5 - d6), 1.0),
            0.0,
        )
        p_bc = b[None, :, :] + (c - b)[None, :, :] * w_bc[:, :, None]
        cand = np.where(m_bc[:, :, None], p_bc, cand)

        # Edge CA
        m_ca = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
        w_ca = np.where(
            np.abs(d2 - d6) > 1e-16,
            d2 / np.where(np.abs(d2 - d6) > 1e-16, d2 - d6, 1.0),
            0.0,
        )
        p_ca = a[None, :, :] + ac[None, :, :] * w_ca[:, :, None]
        cand = np.where(m_ca[:, :, None], p_ca, cand)

        # Edge AB
        m_ab = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
        v_ab = np.where(
            np.abs(d1 - d3) > 1e-16,
            d1 / np.where(np.abs(d1 - d3) > 1e-16, d1 - d3, 1.0),
            0.0,
        )
        p_ab = a[None, :, :] + ab[None, :, :] * v_ab[:, :, None]
        cand = np.where(m_ab[:, :, None], p_ab, cand)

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
    """Zero-dependency nearest-neighbor point index (`mathutils.kdtree` or NumPy)."""

    def __init__(self, points: np.ndarray) -> None:
        self.points = np.ascontiguousarray(points, dtype=np.float64)
        self._kd = None
        if HAS_MATHUTILS and len(self.points) > 0:
            kd = _KDTree(len(self.points))
            for i, p in enumerate(self.points):
                kd.insert((float(p[0]), float(p[1]), float(p[2])), i)
            kd.balance()
            self._kd = kd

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

        # Pure-NumPy chunked fallback
        dists = np.empty(n, dtype=np.float64)
        idxs = np.empty(n, dtype=np.int32)
        chunk = 512
        for start in range(0, n, chunk):
            end = min(start + chunk, n)
            diff = q[start:end, None, :] - self.points[None, :, :]
            d2 = np.sum(diff * diff, axis=2)
            bi = np.argmin(d2, axis=1)
            idxs[start:end] = bi.astype(np.int32)
            dists[start:end] = np.sqrt(np.maximum(d2[np.arange(end - start), bi], 0.0))
        return dists, idxs


class TriangleMeshQuery:
    """Exact triangle-mesh proximity, signed-distance, and barycentric UV query.

    Uses Blender's C++ `mathutils.bvhtree.BVHTree` when available (fast even on
    dense 100k+ queries), with a pure-NumPy fallback for headless unit tests.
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

        if self._bvh is not None:
            find_nearest = self._bvh.find_nearest
            cp = np.empty((n, 3), dtype=np.float64)
            dists = np.empty(n, dtype=np.float64)
            fids = np.empty(n, dtype=np.int32)
            for i, row in enumerate(q):
                loc, _nrm, idx, dist = find_nearest((float(row[0]), float(row[1]), float(row[2])))
                cp[i, 0] = loc[0]
                cp[i, 1] = loc[1]
                cp[i, 2] = loc[2]
                dists[i] = dist
                fids[i] = idx
        else:
            cp, dists, fids = _closest_points_on_triangles_numpy(q, self.verts, self.faces)

        # Compute exact Baerentzen-Aanaes angle-weighted pseudonormal via barycentric weights
        tri = self.faces[fids]
        a = self.verts[tri[:, 0]]
        b = self.verts[tri[:, 1]]
        c = self.verts[tri[:, 2]]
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

        if self._bvh is not None:
            find_nearest = self._bvh.find_nearest
            cp = np.empty((n, 3), dtype=np.float64)
            fids = np.empty(n, dtype=np.int32)
            for i, row in enumerate(q):
                loc, _nrm, idx, _dist = find_nearest((float(row[0]), float(row[1]), float(row[2])))
                cp[i, 0] = loc[0]
                cp[i, 1] = loc[1]
                cp[i, 2] = loc[2]
                fids[i] = idx
        else:
            cp, _d, fids = _closest_points_on_triangles_numpy(q, self.verts, self.faces)

        tri = self.faces[fids]
        a = self.verts[tri[:, 0]]
        b = self.verts[tri[:, 1]]
        c = self.verts[tri[:, 2]]
        u, v, w = _barycentric_weights_batch(cp, a, b, c)

        uv_arr = np.asarray(vert_uvs, dtype=np.float64)
        uv_out = (
            u[:, None] * uv_arr[tri[:, 0]]
            + v[:, None] * uv_arr[tri[:, 1]]
            + w[:, None] * uv_arr[tri[:, 2]]
        )
        return uv_out.astype(np.float32)


def _seam_neighbors(q_pos: np.ndarray, labels: np.ndarray) -> dict[int, dict[int, int]]:
    """Count each vertex once per other island at its quantized position."""
    order = np.lexsort((q_pos[:, 2], q_pos[:, 1], q_pos[:, 0]))
    positions = q_pos[order]
    islands = labels[order]
    changed = np.any(positions[1:] != positions[:-1], axis=1)
    shared = ~changed & (islands[1:] != islands[:-1])
    if not shared.any():
        return {}

    # A position spans islands iff at least one adjacent label changes there.
    groups = np.empty(len(order), np.intp)
    groups[0] = 0
    np.cumsum(changed, out=groups[1:])
    is_seam = np.zeros(groups[-1] + 1, bool)
    is_seam[groups[1:][shared]] = True
    group_by_vertex = np.empty_like(groups)
    group_by_vertex[order] = groups
    seam = np.flatnonzero(is_seam[group_by_vertex])

    # Preserve vertex order and asymmetric counts when one side has duplicates.
    seam_groups = group_by_vertex[seam].tolist()
    seam_labels = labels[seam].tolist()
    members: dict[int, set[int]] = defaultdict(set)
    for group, cid in zip(seam_groups, seam_labels):
        members[group].add(cid)
    neighbors = defaultdict(lambda: defaultdict(int))
    for group, cid in zip(seam_groups, seam_labels):
        for other in members[group]:
            if other != cid:
                neighbors[cid][other] += 1
    return neighbors


def classify_hair_islands(
    verts: np.ndarray,
    faces: np.ndarray,
    uvs: np.ndarray | None,
    normals: np.ndarray | None,
    mat_indices: np.ndarray | None,
    head_center: np.ndarray,
    *,
    deduplicate_inner_shells: bool = True,
    skip_crown_cap: bool = False,
    min_tris: int = 8,
    min_length_m: float = 0.02,
    seam_weld_mm: float = 0.2,
    seam_shared_verts_threshold: int = 8,
    outward_dot_threshold: float = 0.05,
    source_indices: np.ndarray | None = None,
    flow: np.ndarray | None = None,
    require_paired_boundary: bool = False,
) -> tuple[list[CardMesh], dict[str, Any]]:
    """Split a triangulated hair-card mesh into UV islands, pair double shells, and estimate thickness.

    Faithfully implements the Phase 0/1 anime hair-card decomposition:
      - Connected components on UV-split topology preserve crisp UV island boundaries.
      - Quantized 3D positions pair front outer shells with stitched inner back-shells.
      - Outer shell filtering avoids double generation and inverted inside-out strands while
        measuring true artist-sculpted lock thickness from outer-to-inner shell distance.
    """
    h_verts = np.asarray(verts, dtype=np.float64)
    h_faces = np.asarray(faces, dtype=np.int32)
    nv = len(h_verts)
    if nv == 0 or len(h_faces) == 0:
        return [], {"total_islands": 0, "outer_cards": 0, "inner_shells_skipped": 0}

    h_uvs = np.asarray(uvs, dtype=np.float64) if uvs is not None and len(uvs) == nv else None
    if normals is not None and len(normals) == nv:
        h_nrms = np.asarray(normals, dtype=np.float64)
    else:
        _, h_nrms = compute_angle_weighted_normals(h_verts, h_faces)
    h_mats = (
        np.asarray(mat_indices, dtype=np.int32)
        if mat_indices is not None and len(mat_indices) == len(h_faces)
        else np.zeros(len(h_faces), dtype=np.int32)
    )
    hc = np.asarray(head_center, dtype=np.float64)

    _, lbl = connected_components_from_faces(nv, h_faces)
    face_lbl = lbl[h_faces[:, 0]]
    order = np.argsort(face_lbl, kind="stable")
    uniq_isl, starts = np.unique(face_lbl[order], return_index=True)
    face_groups = np.split(order, starts[1:])

    # Quantized seam vertex sharing across UV islands
    weld_scale = 1000.0 / max(seam_weld_mm, 1e-4)
    q_pos = np.round(h_verts * weld_scale).astype(np.int64)
    neighbors = _seam_neighbors(q_pos, lbl)

    islands: dict[int, dict[str, Any]] = {}
    # Visit islands by first face, preserving seam-cluster tie breaking.
    for group in np.argsort(order[starts]):
        cid = int(uniq_isl[group])
        fl = face_groups[group]
        cf = h_faces[fl]
        vs = np.unique(cf)
        cf_local = np.searchsorted(vs, cf).astype(np.int32)

        p = h_verts[vs]
        n = h_nrms[vs]
        u = h_uvs[vs] if h_uvs is not None else None

        v0, v1, v2 = p[cf_local[:, 0]], p[cf_local[:, 1]], p[cf_local[:, 2]]
        fn = np.cross(v1 - v0, v2 - v0)
        fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-9)
        fc = (v0 + v1 + v2) / 3.0
        ov = fc - hc
        ov /= np.maximum(np.linalg.norm(ov, axis=1, keepdims=True), 1e-8)
        out_dot = float(np.mean(np.sum(fn * ov, axis=1)))

        pc = p - p.mean(axis=0)
        ev, _ = np.linalg.eigh(pc.T @ pc / max(len(pc), 1))
        ext = np.sqrt(np.maximum(ev, 0.0)) * 3.464
        length_m, width_m = float(ext[2]), float(ext[1])

        nbrs = neighbors.get(cid, {})

        boundary_size = 0
        if require_paired_boundary and nbrs:
            edges = np.sort(np.vstack([cf[:, [0, 1]], cf[:, [1, 2]], cf[:, [2, 0]]]), axis=1)
            edges, frequencies = np.unique(edges, axis=0, return_counts=True)
            boundary_size = len(np.unique(edges[frequencies == 1]))

        islands[cid] = {
            "boundary_size": boundary_size,
            "island_id": cid,
            "indices": vs,
            "mat_idx": int(h_mats[fl[0]]),
            "n_tris": len(fl),
            "n_verts": len(vs),
            "length_m": length_m,
            "width_m": width_m,
            "out_dot": out_dot,
            "centroid": p.mean(axis=0),
            "nbrs": dict(nbrs),
            "vertices": p.astype(np.float32),
            "normals": n.astype(np.float32),
            "uvs": u.astype(np.float32) if u is not None else None,
            "faces": cf_local,
        }

    # Build seam-paired clusters
    seam_adj: dict[int, set[int]] = defaultdict(set)
    for cid, info in islands.items():
        for o, cnt in info["nbrs"].items():
            # One shared side between adjacent strips is not a second shell.
            perimeter = max(info["boundary_size"], islands[o]["boundary_size"])
            if cnt >= seam_shared_verts_threshold and cnt >= .70 * perimeter:
                seam_adj[cid].add(o)
                seam_adj[o].add(cid)

    visited: set[int] = set()
    clusters: list[list[int]] = []
    for cid in sorted(islands):
        if cid in visited:
            continue
        q = deque([cid])
        visited.add(cid)
        grp: list[int] = []
        while q:
            u_id = q.popleft()
            grp.append(u_id)
            for w_id in seam_adj[u_id]:
                if w_id not in visited:
                    visited.add(w_id)
                    q.append(w_id)
        clusters.append(grp)

    # Optional crown-cap dome detection (large skull-hugging upper dome)
    crown_cluster_idx = -1
    if skip_crown_cap and len(clusters) > 1:
        best_score = -1
        for gi, grp in enumerate(clusters):
            tot_tris = sum(islands[c]["n_tris"] for c in grp)
            outer_g = [
                islands[c]
                for c in grp
                if islands[c]["out_dot"] > 0.78 and islands[c]["n_tris"] >= 80
            ]
            if outer_g:
                c_all = np.vstack([x["vertices"] for x in outer_g])
                if float(c_all[:, 2].mean()) > hc[2] + 0.01 and tot_tris > best_score:
                    best_score = tot_tris
                    crown_cluster_idx = gi

    cards: list[CardMesh] = []
    inner_skipped = 0
    micro_skipped = 0
    crown_skipped = 0
    measured_thicknesses_m: list[float] = []

    for gi, grp in enumerate(clusters):
        if gi == crown_cluster_idx:
            crown_skipped += len(grp)
            continue

        cands = [
            islands[c]
            for c in grp
            if islands[c]["n_tris"] >= min_tris and islands[c]["length_m"] >= min_length_m
        ]
        if not cands:
            micro_skipped += len(grp)
            continue

        if deduplicate_inner_shells and len(grp) > 1:
            pos_outer = [x for x in cands if x["out_dot"] >= outward_dot_threshold]
            if not pos_outer or (require_paired_boundary and len(grp) == 2):
                # A stitched pair can have two positive scores when the
                # estimated head center lies inside the lock.
                pos_outer = [max(cands, key=lambda x: (x["out_dot"], x["n_tris"]))]
            outer_ids = {x["island_id"] for x in pos_outer}
            inner_g = [islands[c] for c in grp if c not in outer_ids]
            inner_skipped += len(inner_g)

            inner_index = None
            if inner_g:
                inner_pts = np.vstack([x["vertices"] for x in inner_g])
                if len(inner_pts) >= 5:
                    inner_index = PointCloudIndex(inner_pts)
        else:
            pos_outer = cands
            inner_index = None

        for x in pos_outer:
            thick_hint = None
            if inner_index is not None:
                dists, _ = inner_index.query_distances(x["vertices"])
                interior = dists[(dists > 0.0005) & (dists < 0.045)]
                if len(interior) >= 4:
                    thick_hint = float(np.median(interior))
                    measured_thicknesses_m.append(thick_hint)

            cards.append(
                CardMesh(
                    name=f"card_isl{x['island_id']:03d}",
                    vertices=x["vertices"],
                    faces=x["faces"],
                    uvs=x["uvs"],
                    normals=x["normals"],
                    island_id=int(x["island_id"]),
                    material_index=int(x["mat_idx"]),
                    sculpted_thickness_m=thick_hint,
                    out_dot=float(x["out_dot"]),
                    length_m=float(x["length_m"]),
                    width_m=float(x["width_m"]),
                    source_indices=(source_indices[x["indices"]] if source_indices is not None else x["indices"]),
                    flow=flow[x["indices"]] if flow is not None else None,
                )
            )

    cards.sort(key=lambda c: (-len(c.faces), c.island_id))

    report = {
        "total_islands": len(islands),
        "seam_clusters": len(clusters),
        "outer_cards": len(cards),
        "inner_shells_skipped": inner_skipped,
        "micro_islands_skipped": micro_skipped,
        "crown_islands_skipped": crown_skipped,
        "paired_thickness_count": len(measured_thicknesses_m),
        "median_thickness_mm": round(float(np.median(measured_thicknesses_m)) * 1000.0, 2)
        if measured_thicknesses_m
        else None,
    }
    return cards, report
