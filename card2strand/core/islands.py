"""Hair-card island extraction, seam-shell pairing, and thickness estimation.

Pure-NumPy topology helpers with zero third-party dependencies:
  - Vectorized Shiloach-Vishkin hook-and-compress connected components yielding
    deterministic minimum-vertex canonical IDs.
  - Quantized 3D seam-vertex pairing & outer/inner back-shell deduplication
    with artist-sculpted lock thickness estimation.
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any

import numpy as np

from .spatial import PointCloudIndex, compute_angle_weighted_normals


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
    """Find vertex connected components via vectorized Shiloach-Vishkin hook-and-compress.

    Produces exact connected-component equivalence with deterministic
    minimum-vertex canonical IDs remapped contiguously to ``[0, K - 1]``.
    """
    if n_verts <= 0:
        return 0, np.empty(0, dtype=np.int32)

    parent = np.arange(n_verts, dtype=np.int32)
    f = np.asarray(faces, dtype=np.int32)
    if f.size == 0:
        return int(n_verts), parent

    u = np.concatenate((f[:, 0], f[:, 1], f[:, 2]))
    v = np.concatenate((f[:, 1], f[:, 2], f[:, 0]))
    while u.size:
        pu = parent[u]
        pv = parent[v]
        diff = pu != pv
        if not diff.any():
            break
        u = u[diff]
        v = v[diff]
        pu_d = pu[diff]
        pv_d = pv[diff]
        # Hook each higher root onto the smallest adjacent root (order-independent).
        np.minimum.at(parent, np.maximum(pu_d, pv_d), np.minimum(pu_d, pv_d))
        # Pointer-jumping compression to fixed point.
        while True:
            next_parent = parent[parent]
            if np.array_equal(next_parent, parent):
                break
            parent = next_parent

    components, labels = np.unique(parent, return_inverse=True)
    return int(len(components)), labels.astype(np.int32)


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
    neighbors: dict[int, dict[int, int]] = defaultdict(lambda: defaultdict(int))
    for group, cid in zip(seam_groups, seam_labels):
        for other in members[group]:
            if other != cid:
                neighbors[cid][other] += 1
    return neighbors


def _measure_island_metrics(
    h_verts: np.ndarray,
    h_faces: np.ndarray,
    h_uvs: np.ndarray | None,
    h_nrms: np.ndarray,
    h_mats: np.ndarray,
    hc: np.ndarray,
    lbl: np.ndarray,
    neighbors: dict[int, dict[int, int]],
    *,
    require_paired_boundary: bool,
) -> dict[int, dict[str, Any]]:
    """Measure per-island PCA extents, outward normal alignment, and seam boundaries."""
    face_lbl = lbl[h_faces[:, 0]]
    order = np.argsort(face_lbl, kind="stable")
    uniq_isl, starts = np.unique(face_lbl[order], return_index=True)
    face_groups = np.split(order, starts[1:])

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
    return islands


def _build_seam_clusters(
    islands: dict[int, dict[str, Any]],
    seam_shared_verts_threshold: int,
) -> list[list[int]]:
    """Group islands linked along stitched seams into BFS clusters."""
    seam_adj: dict[int, set[int]] = defaultdict(set)
    for cid, info in islands.items():
        for o, cnt in info["nbrs"].items():
            # One shared side between adjacent strips is not a second shell.
            perimeter = max(info["boundary_size"], islands[o]["boundary_size"])
            if cnt >= seam_shared_verts_threshold and cnt >= 0.70 * perimeter:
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
    return clusters


def _select_crown_cluster(
    clusters: list[list[int]],
    islands: dict[int, dict[str, Any]],
    hc: np.ndarray,
    skip_crown_cap: bool,
) -> int:
    """Identify the largest upper skull-hugging dome cluster when crown skipping is enabled."""
    if not skip_crown_cap or len(clusters) <= 1:
        return -1

    crown_cluster_idx = -1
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
    return crown_cluster_idx


def _build_outer_cards(
    clusters: list[list[int]],
    islands: dict[int, dict[str, Any]],
    crown_cluster_idx: int,
    *,
    deduplicate_inner_shells: bool,
    min_tris: int,
    min_length_m: float,
    outward_dot_threshold: float,
    source_indices: np.ndarray | None,
    flow: np.ndarray | None,
    require_paired_boundary: bool,
) -> tuple[list[CardMesh], dict[str, Any]]:
    """Filter outer card shells, measure paired thickness, and build sorted CardMesh list."""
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
                    source_indices=(
                        source_indices[x["indices"]] if source_indices is not None else x["indices"]
                    ),
                    flow=flow[x["indices"]] if flow is not None else None,
                )
            )

    cards.sort(key=lambda c: (-len(c.faces), c.island_id))

    report: dict[str, Any] = {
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

    # Quantized seam vertex sharing across UV islands
    weld_scale = 1000.0 / max(seam_weld_mm, 1e-4)
    q_pos = np.round(h_verts * weld_scale).astype(np.int64)
    neighbors = _seam_neighbors(q_pos, lbl)

    islands = _measure_island_metrics(
        h_verts,
        h_faces,
        h_uvs,
        h_nrms,
        h_mats,
        hc,
        lbl,
        neighbors,
        require_paired_boundary=require_paired_boundary,
    )
    clusters = _build_seam_clusters(islands, seam_shared_verts_threshold)
    crown_cluster_idx = _select_crown_cluster(clusters, islands, hc, skip_crown_cap)
    return _build_outer_cards(
        clusters,
        islands,
        crown_cluster_idx,
        deduplicate_inner_shells=deduplicate_inner_shells,
        min_tris=min_tris,
        min_length_m=min_length_m,
        outward_dot_threshold=outward_dot_threshold,
        source_indices=source_indices,
        flow=flow,
        require_paired_boundary=require_paired_boundary,
    )
