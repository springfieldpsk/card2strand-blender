"""Centerline guide extraction and Bishop frame construction for hair cards.

Pure-NumPy helpers (zero ``bpy`` dependency) extracted from ``generator.py``:
  1. Outward-oriented face/vertex normal computation relative to head center.
  2. Root/tip disambiguation via UV-axis PCA correlation or scalp proximity.
  3. Gaussian-weighted centerline sampling with Laplacian smoothing.
  4. Parallel-transport (Bishop) orthonormal frames ``(T, N, B)`` and
     per-station elliptical half-width / half-thickness estimation.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .geometry import CardMesh, PointCloudIndex

__all__ = ["extract_card_guide"]


def _compute_oriented_normals(
    card: CardMesh,
    verts: np.ndarray,
    faces: np.ndarray,
    hc: np.ndarray,
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray, np.ndarray]:
    """Compute face areas, triangle centers, and outward-oriented vertex/face normals."""
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    face_normals_raw = np.cross(v1 - v0, v2 - v0)
    face_areas = 0.5 * np.linalg.norm(face_normals_raw, axis=1)
    total_area = float(face_areas.sum())
    face_nrm = face_normals_raw / np.maximum(2.0 * face_areas[:, None], 1e-10)
    tri_centers = (v0 + v1 + v2) / 3.0

    if card.normals is not None and len(card.normals) == len(verts):
        v_nrm = card.normals.astype(np.float64)
    else:
        v_nrm = np.zeros_like(verts)
        for fi, (a, b, c) in enumerate(faces):
            v_nrm[a] += face_normals_raw[fi]
            v_nrm[b] += face_normals_raw[fi]
            v_nrm[c] += face_normals_raw[fi]
    v_nrm /= np.maximum(np.linalg.norm(v_nrm, axis=1, keepdims=True), 1e-8)

    # Orient normals outward relative to head center
    out_vec = verts - hc
    out_vec /= np.maximum(np.linalg.norm(out_vec, axis=1, keepdims=True), 1e-8)
    if float(np.mean(np.sum(v_nrm * out_vec, axis=1))) < 0.0:
        v_nrm = -v_nrm
        face_nrm = -face_nrm

    return face_areas, total_area, tri_centers, v_nrm, face_nrm


def _axis_pca_corr(coords: np.ndarray, span: float, pca1: np.ndarray, n_verts: int) -> float:
    """Absolute Pearson correlation between a UV axis and the card's primary PCA axis."""
    if span <= 1e-4 or n_verts <= 2:
        return 0.0
    corr = abs(float(np.corrcoef(coords, pca1)[0, 1]))
    return 0.0 if np.isnan(corr) else corr


def _resolve_uv_parameter(
    card: CardMesh,
    verts: np.ndarray,
    pca1: np.ndarray,
) -> tuple[np.ndarray | None, str]:
    """Derive a normalized longitudinal parameter from UVs when strongly aligned with PCA1."""
    if card.uvs is None or len(card.uvs) != len(verts):
        return None, "scalp_distance_fallback"
    uv = card.uvs.astype(np.float64)
    du = float(uv[:, 0].max() - uv[:, 0].min())
    dv = float(uv[:, 1].max() - uv[:, 1].min())
    ru = _axis_pca_corr(uv[:, 0], du, pca1, len(verts))
    rv = _axis_pca_corr(uv[:, 1], dv, pca1, len(verts))
    if rv >= 0.65 and rv >= ru - 0.08:
        return (uv[:, 1] - uv[:, 1].min()) / max(dv, 1e-8), "uv_v"
    if ru >= 0.65:
        return (uv[:, 0] - uv[:, 0].min()) / max(du, 1e-8), "uv_u_rotated"
    return None, "scalp_distance_fallback"


def _resolve_fallback_parameter(
    verts: np.ndarray,
    d_scalp_v: np.ndarray,
    pca1: np.ndarray,
    has_scalp: bool,
) -> np.ndarray:
    """Build normalized longitudinal parameter from PCA1 and scalp proximity."""
    low_mask = pca1 <= np.percentile(pca1, 20)
    high_mask = pca1 >= np.percentile(pca1, 80)
    if has_scalp:
        if float(d_scalp_v[low_mask].mean()) > float(d_scalp_v[high_mask].mean()):
            pca1 = -pca1
    elif float(verts[low_mask, 2].mean()) < float(verts[high_mask, 2].mean()):
        # Without scalp mesh, prefer higher Z as root end
        pca1 = -pca1

    p_norm = (pca1 - pca1.min()) / max(float(pca1.max() - pca1.min()), 1e-8)
    d_norm = (d_scalp_v - d_scalp_v.min()) / max(float(d_scalp_v.max() - d_scalp_v.min()), 1e-8)
    s_v = 0.60 * d_norm + 0.40 * p_norm if has_scalp else p_norm
    return (s_v - s_v.min()) / max(float(s_v.max() - s_v.min()), 1e-8)


def _enforce_root_end(
    s_v: np.ndarray,
    verts: np.ndarray,
    d_scalp_v: np.ndarray,
    has_scalp: bool,
) -> np.ndarray:
    """Guarantee t=0 is the root end using dual-end cranium-hugging high-Z tie-breaking."""
    lo_m = s_v <= 0.15
    hi_m = s_v >= 0.85
    if not (lo_m.any() and hi_m.any()):
        return s_v
    z_lo = float(verts[lo_m, 2].mean())
    z_hi = float(verts[hi_m, 2].mean())
    if has_scalp:
        d_lo = float(d_scalp_v[lo_m].mean())
        d_hi = float(d_scalp_v[hi_m].mean())
        if max(d_lo, d_hi) < 0.028:
            if z_lo < z_hi:
                return 1.0 - s_v
        elif d_lo > d_hi + 0.003 or abs(d_lo - d_hi) <= 0.003 and z_lo < z_hi:
            return 1.0 - s_v
    elif z_lo < z_hi:
        return 1.0 - s_v
    return s_v


def _resolve_guide_parameter(
    card: CardMesh,
    verts: np.ndarray,
    d_scalp_v: np.ndarray,
    has_scalp: bool,
    ignore_uv: bool,
) -> tuple[np.ndarray, str]:
    """Resolve normalized root-to-tip parameter s_v in [0, 1] and its detection mode."""
    vc = verts - verts.mean(axis=0)
    _evals, evecs = np.linalg.eigh(vc.T @ vc / max(len(vc), 1))
    pca1 = vc @ evecs[:, 2]

    s_v: np.ndarray | None = None
    param_mode = "scalp_distance_fallback"
    if not ignore_uv:
        s_v, param_mode = _resolve_uv_parameter(card, verts, pca1)
    if s_v is None:
        s_v = _resolve_fallback_parameter(verts, d_scalp_v, pca1, has_scalp)
        param_mode = "scalp_distance_fallback"

    return _enforce_root_end(s_v, verts, d_scalp_v, has_scalp), param_mode


def _build_station_cloud(
    verts: np.ndarray,
    faces: np.ndarray,
    tri_centers: np.ndarray,
    v_nrm: np.ndarray,
    face_nrm: np.ndarray,
    s_v: np.ndarray,
    face_areas: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Combine vertices and triangle centers into an area-weighted sampling cloud."""
    s_tri = (s_v[faces[:, 0]] + s_v[faces[:, 1]] + s_v[faces[:, 2]]) / 3.0
    v_weights = np.zeros(len(verts), dtype=np.float64)
    for fi, (a, b, c) in enumerate(faces):
        wa = face_areas[fi] / 3.0
        v_weights[a] += wa
        v_weights[b] += wa
        v_weights[c] += wa

    pts_cloud = np.vstack([verts, tri_centers])
    nrm_cloud = np.vstack([v_nrm, face_nrm])
    s_cloud = np.concatenate([s_v, s_tri])
    w_cloud = np.maximum(np.concatenate([v_weights, face_areas]), 1e-10)
    return pts_cloud, nrm_cloud, s_cloud, w_cloud


def _sample_guide_stations(
    pts_cloud: np.ndarray,
    nrm_cloud: np.ndarray,
    s_cloud: np.ndarray,
    w_cloud: np.ndarray,
    t_grid: np.ndarray,
    sigma_t: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample Gaussian-weighted centerline points and normals along t_grid with Laplacian smoothing."""
    m_points = len(t_grid)
    centerline = np.zeros((m_points, 3), dtype=np.float64)
    normals = np.zeros((m_points, 3), dtype=np.float64)

    for k, tk in enumerate(t_grid):
        sig = sigma_t * (0.55 if k in (0, m_points - 1) else 1.0)
        wk = w_cloud * np.exp(-0.5 * ((s_cloud - tk) / sig) ** 2)
        if wk.sum() < 1e-12:
            idx = int(np.argmin(np.abs(s_cloud - tk)))
            centerline[k] = pts_cloud[idx]
            normals[k] = nrm_cloud[idx]
        else:
            wk /= wk.sum()
            centerline[k] = (wk[:, None] * pts_cloud).sum(axis=0)
            nk = (wk[:, None] * nrm_cloud).sum(axis=0)
            normals[k] = nk / max(float(np.linalg.norm(nk)), 1e-8)

    # Gentle 2-pass Laplacian smoothing on interior centerline points
    for _ in range(2):
        c_new = centerline.copy()
        c_new[1:-1] = 0.22 * centerline[:-2] + 0.56 * centerline[1:-1] + 0.22 * centerline[2:]
        centerline = c_new

    return centerline, normals


def _build_bishop_frames(
    centerline: np.ndarray,
    normals: np.ndarray,
    hc: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build parallel-transport orthonormal frames (T, N, B) along a centerline curve."""
    m_points = len(centerline)
    tangents = np.zeros_like(centerline)
    tangents[0] = centerline[1] - centerline[0]
    tangents[-1] = centerline[-1] - centerline[-2]
    tangents[1:-1] = centerline[2:] - centerline[:-2]
    tangents /= np.maximum(np.linalg.norm(tangents, axis=1, keepdims=True), 1e-8)

    binormals = np.zeros_like(centerline)
    orth_normals = np.zeros_like(centerline)
    for k in range(m_points):
        tk = tangents[k]
        nk = normals[k] - np.dot(normals[k], tk) * tk
        n_norm = float(np.linalg.norm(nk))
        if n_norm < 1e-5:
            radial = centerline[k] - hc
            nk = radial - np.dot(radial, tk) * tk
            n_norm = float(np.linalg.norm(nk))
        if n_norm < 1e-5:
            ref = np.array([1.0, 0.0, 0.0]) if abs(tk[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
            nk = ref - np.dot(ref, tk) * tk
            n_norm = float(np.linalg.norm(nk))
        nk /= max(n_norm, 1e-8)
        if k > 0 and np.dot(nk, orth_normals[k - 1]) < 0.0:
            nk = -nk
        bk = np.cross(nk, tk)
        bk /= max(float(np.linalg.norm(bk)), 1e-8)
        nk = np.cross(tk, bk)
        nk /= max(float(np.linalg.norm(nk)), 1e-8)
        orth_normals[k] = nk
        binormals[k] = bk

    return tangents, orth_normals, binormals


def _estimate_guide_widths(
    pts_cloud: np.ndarray,
    s_cloud: np.ndarray,
    centerline: np.ndarray,
    binormals: np.ndarray,
    t_grid: np.ndarray,
    sigma_t: float,
    thickness_hint_m: float | None,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Estimate smoothed per-station half-widths and elliptical half-thicknesses."""
    half_widths = np.zeros(len(t_grid), dtype=np.float64)
    for k, tk in enumerate(t_grid):
        band = np.abs(s_cloud - tk) <= max(sigma_t * 1.4, 0.08)
        if band.sum() >= 3:
            rel = pts_cloud[band] - centerline[k]
            lat = rel @ binormals[k]
            hw = float(np.percentile(np.abs(lat), 92))
        else:
            hw = 0.012
        half_widths[k] = np.clip(hw, 0.0025, 0.055)

    hw_sm = half_widths.copy()
    hw_sm[1:-1] = 0.25 * half_widths[:-2] + 0.5 * half_widths[1:-1] + 0.25 * half_widths[2:]
    half_widths = hw_sm
    half_widths[-1] = min(half_widths[-1], max(0.002, 0.45 * float(np.median(half_widths))))

    med_hw = float(np.median(half_widths))
    if thickness_hint_m is not None and thickness_hint_m > 0.002:
        base_half_thick = float(np.clip(0.55 * thickness_hint_m, 0.0035, 0.014))
    else:
        base_half_thick = float(np.clip(0.42 * med_hw, 0.004, 0.012))

    thick_env = (0.65 + 0.35 * np.sin(np.pi * np.power(t_grid, 0.8))) * (
        1.0 - 0.55 * np.power(t_grid, 2.0)
    )
    half_thicknesses = np.clip(base_half_thick * thick_env, 0.0018, 0.015)
    return half_widths, half_thicknesses, med_hw, base_half_thick


def extract_card_guide(
    card: CardMesh,
    scalp_index: PointCloudIndex | None,
    head_center: np.ndarray,
    m_points: int,
    *,
    ignore_uv: bool = False,
    thickness_hint_m: float | None = None,
) -> dict[str, Any]:
    """Extract smooth centerline guide curve, Bishop frame (T, N, B), width w(t), and thickness h(t)."""
    verts = card.vertices.astype(np.float64)
    faces = card.faces
    hc = np.asarray(head_center, dtype=np.float64)

    face_areas, total_area, tri_centers, v_nrm, face_nrm = _compute_oriented_normals(
        card, verts, faces, hc
    )

    has_scalp = scalp_index is not None and len(scalp_index.points) > 0
    if has_scalp and scalp_index is not None:
        d_scalp_v, _ = scalp_index.query_distances(verts)
    else:
        d_scalp_v = np.linalg.norm(verts - hc[None, :], axis=1)

    s_v, param_mode = _resolve_guide_parameter(card, verts, d_scalp_v, has_scalp, ignore_uv)
    pts_cloud, nrm_cloud, s_cloud, w_cloud = _build_station_cloud(
        verts, faces, tri_centers, v_nrm, face_nrm, s_v, face_areas
    )

    t_grid = np.linspace(0.0, 1.0, m_points)
    sigma_t = max(0.95 / max(m_points - 1, 1), 0.045)
    centerline, normals = _sample_guide_stations(pts_cloud, nrm_cloud, s_cloud, w_cloud, t_grid, sigma_t)
    tangents, orth_normals, binormals = _build_bishop_frames(centerline, normals, hc)
    half_widths, half_thicknesses, med_hw, base_half_thick = _estimate_guide_widths(
        pts_cloud, s_cloud, centerline, binormals, t_grid, sigma_t, thickness_hint_m
    )

    arc_len = float(np.linalg.norm(np.diff(centerline, axis=0), axis=1).sum())
    return {
        "name": card.name,
        "param_mode": param_mode,
        "area_m2": total_area,
        "arc_length_m": arc_len,
        "median_width_m": 2.0 * med_hw,
        "base_thickness_m": 2.0 * base_half_thick,
        "centerline": centerline.astype(np.float32),
        "tangents": tangents.astype(np.float32),
        "normals": orth_normals.astype(np.float32),
        "binormals": binormals.astype(np.float32),
        "half_widths": half_widths.astype(np.float32),
        "half_thicknesses": half_thicknesses.astype(np.float32),
    }
