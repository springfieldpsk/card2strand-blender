"""Core Card-to-Strand Volumetric Hair Generator (Original 18k Algorithm).

Faithfully encapsulates the Phase 1 procedural Card-to-Strand volumetric hair
pipeline with zero external dependencies (pure NumPy + optional Blender mathutils):
  1. Root/tip disambiguation (UV V-axis preferred, automatic 90-deg U-axis
     detection, and shortest-distance-to-scalp + PCA fallback when UV is absent
     or ignored; high-Z tie-breaker when both ends hug the cranium).
  2. Smooth centerline guide extraction with Bishop / parallel-transport
     orthonormal frames (T, N, B), per-station half-width w(t) & thickness h(t).
  3. Concentric 2D Halton low-discrepancy elliptical cross-section volumetric
     scattering (eliminating flat paper-card silhouettes from side views).
  4. Multi-subclump tip convergence, root-zeroed 3-octave pseudo-curl noise,
     deterministic flyaways, and calibrated root-to-tip radius taper.
  5. Optional exact barycentric UV texture color sampling (before curl noise so
     highlight streaks remain locked to source cards).
  6. Optional exact triangle-surface scalp root snapping (with max snap distance
     guard so high ponytails keep their sculpted tie roots) & watertight
     head-collider clearance guard.
"""
from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any

import numpy as np

from .color_sampling import bilinear_sample_image
from .geometry import CardMesh, PointCloudIndex, TriangleMeshQuery


@dataclass
class GenerationConfig:
    """User-configurable parameters for volumetric Card-to-Strand generation."""

    n_strands: int = 18_000
    points_per_strand: int = 16
    seed: int = 42
    ignore_uv: bool = False
    clump_strength: float = 0.62
    noise_amp_mm: float = 4.0
    flyaway_ratio: float = 0.04
    thickness_scale: float = 1.0
    root_radius_mm: float = 0.33
    tip_radius_ratio: float = 0.30
    snap_roots_to_scalp: bool = True
    max_root_snap_mm: float = 36.0
    collider_clearance_mm: float = 2.5
    sample_uv_colors: bool = True


def _halton_1d(n: int, base: int, offset: int = 1) -> np.ndarray:
    """Compute vectorized 1D Halton radical-inverse sequence values in ``[0, 1)``."""
    if n <= 0:
        return np.empty(0, dtype=np.float64)
    indices = np.arange(offset, offset + n, dtype=np.int64)
    out = np.zeros(n, dtype=np.float64)
    inv_base = 1.0
    while indices.any():
        inv_base /= base
        indices, rem = np.divmod(indices, base)
        out += inv_base * rem
    return out


def sample_halton_disk(n: int, rng: np.random.Generator, offset: int = 1) -> np.ndarray:
    """Low-discrepancy Shirley-Chiu concentric disk samples in unit circle [-1, 1]^2."""
    u1 = (_halton_1d(n, 2, offset) + rng.uniform(0.0, 1.0)) % 1.0
    u2 = (_halton_1d(n, 3, offset) + rng.uniform(0.0, 1.0)) % 1.0
    a = 2.0 * u1 - 1.0
    b = 2.0 * u2 - 1.0
    r = np.zeros(n, dtype=np.float64)
    phi = np.zeros(n, dtype=np.float64)
    mask_nonzero = (np.abs(a) > 1e-12) | (np.abs(b) > 1e-12)
    m1 = mask_nonzero & (np.abs(a) > np.abs(b))
    m2 = mask_nonzero & (~m1)
    r[m1] = a[m1]
    phi[m1] = (np.pi / 4.0) * (b[m1] / a[m1])
    r[m2] = b[m2]
    phi[m2] = (np.pi / 2.0) - (np.pi / 4.0) * (a[m2] / b[m2])
    return np.stack([r * np.cos(phi), r * np.sin(phi)], axis=-1).astype(np.float32)


def compute_smooth_curl_noise(pts: np.ndarray, seed: int) -> np.ndarray:
    """Deterministic multi-octave 3D trigonometric pseudo-curl noise field."""
    rng = np.random.default_rng(seed + 104729)
    freqs = (16.0, 34.0, 68.0)
    amps = (1.0, 0.45, 0.2)
    out = np.zeros_like(pts, dtype=np.float32)
    for freq, amp in zip(freqs, amps):
        k = rng.normal(0.0, 1.0, size=(3, 3)).astype(np.float32)
        k /= np.maximum(np.linalg.norm(k, axis=1, keepdims=True), 1e-6)
        k *= freq
        ph = rng.uniform(0.0, 2.0 * np.pi, size=(3,)).astype(np.float32)
        arg = pts @ k.T + ph
        s = np.sin(arg)
        c = np.cos(arg)
        out[..., 0] += amp * (s[..., 1] - c[..., 2])
        out[..., 1] += amp * (s[..., 2] - c[..., 0])
        out[..., 2] += amp * (s[..., 0] - c[..., 1])
    return out / sum(amps)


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

    # Distances to scalp (or radial distance to head center if no scalp mesh supplied)
    if scalp_index is not None and len(scalp_index.points) > 0:
        d_scalp_v, _ = scalp_index.query_distances(verts)
    else:
        d_scalp_v = np.linalg.norm(verts - hc[None, :], axis=1)

    vc = verts - verts.mean(axis=0)
    _evals, evecs = np.linalg.eigh(vc.T @ vc / max(len(vc), 1))
    pca1 = vc @ evecs[:, 2]

    # Step 1: Longitudinal parameter s_v in [0, 1]
    param_mode = "scalp_distance_fallback"
    s_v: np.ndarray | None = None
    if not ignore_uv and card.uvs is not None and len(card.uvs) == len(verts):
        uv = card.uvs.astype(np.float64)
        du = float(uv[:, 0].max() - uv[:, 0].min())
        dv = float(uv[:, 1].max() - uv[:, 1].min())
        ru = abs(float(np.corrcoef(uv[:, 0], pca1)[0, 1])) if du > 1e-4 and len(verts) > 2 else 0.0
        rv = abs(float(np.corrcoef(uv[:, 1], pca1)[0, 1])) if dv > 1e-4 and len(verts) > 2 else 0.0
        if np.isnan(ru):
            ru = 0.0
        if np.isnan(rv):
            rv = 0.0
        if rv >= 0.65 and rv >= ru - 0.08:
            s_v = (uv[:, 1] - uv[:, 1].min()) / max(dv, 1e-8)
            param_mode = "uv_v"
        elif ru >= 0.65:
            s_v = (uv[:, 0] - uv[:, 0].min()) / max(du, 1e-8)
            param_mode = "uv_u_rotated"

    if s_v is None:
        low_mask = pca1 <= np.percentile(pca1, 20)
        high_mask = pca1 >= np.percentile(pca1, 80)
        if scalp_index is not None and len(scalp_index.points) > 0:
            if float(d_scalp_v[low_mask].mean()) > float(d_scalp_v[high_mask].mean()):
                pca1 = -pca1
        else:
            # Without scalp mesh, prefer higher Z as root end
            if float(verts[low_mask, 2].mean()) < float(verts[high_mask, 2].mean()):
                pca1 = -pca1
        p_norm = (pca1 - pca1.min()) / max(float(pca1.max() - pca1.min()), 1e-8)
        d_norm = (d_scalp_v - d_scalp_v.min()) / max(float(d_scalp_v.max() - d_scalp_v.min()), 1e-8)
        if scalp_index is not None and len(scalp_index.points) > 0:
            s_v = 0.60 * d_norm + 0.40 * p_norm
        else:
            s_v = p_norm
        s_v = (s_v - s_v.min()) / max(float(s_v.max() - s_v.min()), 1e-8)
        param_mode = "scalp_distance_fallback"

    # Guarantee t=0 is the root end (dual-end cranium-hugging high-Z tie-breaker)
    lo_m = s_v <= 0.15
    hi_m = s_v >= 0.85
    if lo_m.any() and hi_m.any():
        z_lo = float(verts[lo_m, 2].mean())
        z_hi = float(verts[hi_m, 2].mean())
        if scalp_index is not None and len(scalp_index.points) > 0:
            d_lo = float(d_scalp_v[lo_m].mean())
            d_hi = float(d_scalp_v[hi_m].mean())
            if max(d_lo, d_hi) < 0.028:
                if z_lo < z_hi:
                    s_v = 1.0 - s_v
            elif d_lo > d_hi + 0.003 or abs(d_lo - d_hi) <= 0.003 and z_lo < z_hi:
                s_v = 1.0 - s_v
        else:
            if z_lo < z_hi:
                s_v = 1.0 - s_v

    # Dense sample cloud: vertices + face centers (weighted by local area)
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

    # Step 2: Sample centerline, normal, width along m_points stations in t in [0, 1]
    t_grid = np.linspace(0.0, 1.0, m_points)
    sigma_t = max(0.95 / max(m_points - 1, 1), 0.045)

    centerline = np.zeros((m_points, 3), dtype=np.float64)
    normals = np.zeros((m_points, 3), dtype=np.float64)
    half_widths = np.zeros(m_points, dtype=np.float64)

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

    # Bishop / parallel-transport orthonormal frames (T, N, B)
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

    seg_lens = np.linalg.norm(np.diff(centerline, axis=0), axis=1)
    arc_len = float(seg_lens.sum())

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


def generate_strands_from_card_meshes(
    cards: list[CardMesh],
    *,
    head_center: np.ndarray,
    config: GenerationConfig | None = None,
    scalp_mesh: tuple[np.ndarray, np.ndarray] | None = None,
    collider_mesh: tuple[np.ndarray, np.ndarray] | None = None,
    texture_linear_rgb: np.ndarray | None = None,
    texture_origin_bottom_left: bool = True,
) -> dict[str, Any]:
    """Run full Card-to-Strand generation on extracted CardMesh islands."""
    if not cards:
        raise ValueError("No valid hair-card islands available for strand generation.")

    cfg = config or GenerationConfig()
    t0 = time.perf_counter()
    rng = np.random.default_rng(cfg.seed)
    hc = np.asarray(head_center, dtype=np.float64)

    scalp_index = None
    scalp_query = None
    if scalp_mesh is not None and len(scalp_mesh[0]) > 0 and len(scalp_mesh[1]) > 0:
        scalp_index = PointCloudIndex(scalp_mesh[0])
        scalp_query = TriangleMeshQuery(scalp_mesh[0], scalp_mesh[1])

    m_points = max(4, int(cfg.points_per_strand))

    guides: list[dict[str, Any]] = []
    for card in cards:
        g = extract_card_guide(
            card=card,
            scalp_index=scalp_index,
            head_center=hc,
            m_points=m_points,
            ignore_uv=cfg.ignore_uv,
            thickness_hint_m=card.sculpted_thickness_m,
        )
        guides.append(g)

    # Allocate strand counts across cards proportionally to sqrt(area * width)
    weights = np.array(
        [max(np.sqrt(g["area_m2"] * max(g["median_width_m"], 0.01)), 1e-4) for g in guides],
        dtype=np.float64,
    )
    weights /= weights.sum()
    n_target = max(len(guides) * 4, int(cfg.n_strands))
    counts = np.maximum(np.round(weights * n_target).astype(int), 4)
    diff = int(n_target - counts.sum())
    if diff != 0:
        order = np.argsort(-weights)
        for k in range(abs(diff)):
            idx = int(order[k % len(order)])
            counts[idx] = max(4, counts[idx] + (1 if diff > 0 else -1))
    n_total = int(counts.sum())

    t_grid = np.linspace(0.0, 1.0, m_points, dtype=np.float32)
    clump_env = np.power(t_grid, 1.65)
    noise_env = np.power(t_grid, 1.35) * (1.0 - 0.18 * np.power(t_grid, 3.0))

    positions = np.empty((n_total, m_points, 3), dtype=np.float32)
    strand_radii = np.empty((n_total, m_points), dtype=np.float32)
    card_ids = np.empty(n_total, dtype=np.int32)
    is_flyaway = np.zeros(n_total, dtype=np.bool_)
    guide_indices: list[int] = []

    do_uv_sample = bool(cfg.sample_uv_colors) and any(c.uvs is not None for c in cards)
    strand_uvs = np.zeros((n_total, m_points, 2), dtype=np.float32) if do_uv_sample else None
    do_tex_sample = do_uv_sample and (texture_linear_rgb is not None)
    strand_colors = np.ones((n_total, m_points, 3), dtype=np.float32) if do_tex_sample else None

    root_rad_m = max(float(cfg.root_radius_mm) * 1e-3, 1e-5)
    tip_keep = float(np.clip(cfg.tip_radius_ratio, 0.05, 1.0))
    rad_profile = root_rad_m * (1.0 - (1.0 - tip_keep) * np.power(t_grid, 1.75))
    noise_amp_m = max(float(cfg.noise_amp_mm) * 1e-3, 0.0)

    cursor = 0
    for ci, (card, g) in enumerate(zip(cards, guides)):
        nc = int(counts[ci])
        c_pos = g["centerline"]
        c_nrm = g["normals"]
        c_bin = g["binormals"]
        hw = g["half_widths"]
        ht = g["half_thicknesses"] * float(cfg.thickness_scale)

        disk = sample_halton_disk(nc, rng, offset=1 + ci * 97)
        disk[0] = (0.0, 0.0)
        guide_indices.append(cursor)

        n_sub = 3 if g["median_width_m"] > 0.065 else (2 if g["median_width_m"] > 0.038 else 1)
        if n_sub == 1:
            sub_centers = np.array([[0.0, 0.0]], dtype=np.float32)
        else:
            xs = np.linspace(-0.48, 0.48, n_sub, dtype=np.float32)
            sub_centers = np.stack([xs, np.zeros_like(xs)], axis=-1)
        d2_sub = np.sum((disk[:, None, :] - sub_centers[None, :, :]) ** 2, axis=-1)
        target_disk = sub_centers[np.argmin(d2_sub, axis=1)]

        fly = np.zeros(nc, dtype=np.bool_)
        n_fly = max(1, int(round(nc * cfg.flyaway_ratio))) if (nc >= 12 and cfg.flyaway_ratio > 0.0) else 0
        if n_fly > 0:
            fly_idx = rng.choice(np.arange(1, nc), size=min(n_fly, nc - 1), replace=False)
            fly[fly_idx] = True

        c_str = np.where(
            fly,
            cfg.clump_strength * 0.20,
            cfg.clump_strength * rng.uniform(0.78, 1.0, size=nc),
        ).astype(np.float32)
        mix = np.clip(c_str[:, None] * clump_env[None, :], 0.0, 0.96)
        eff_disk = disk[:, None, :] * (1.0 - mix[:, :, None]) + target_disk[:, None, :] * mix[:, :, None]

        if fly.any():
            fly_scale = np.ones((nc, 1, 1), dtype=np.float32)
            fly_scale[fly] = rng.uniform(1.18, 1.48, size=(int(fly.sum()), 1, 1)).astype(np.float32)
            eff_disk *= fly_scale
            eff_disk[fly, :, 1] += 0.25 * t_grid[None, :]

        lat_off = eff_disk[:, :, 0] * hw[None, :]
        nrm_off = (eff_disk[:, :, 1] + 0.18) * ht[None, :]
        pts = (
            c_pos[None, :, :]
            + lat_off[:, :, None] * c_bin[None, :, :]
            + nrm_off[:, :, None] * c_nrm[None, :, :]
        )

        # Sample exact UVs on source card BEFORE curl noise so texture streaks stay locked
        if do_uv_sample and card.uvs is not None and strand_uvs is not None:
            card_query = TriangleMeshQuery(card.vertices, card.faces)
            uv_pts = card_query.sample_barycentric_uvs(pts.reshape(-1, 3), card.uvs).reshape(nc, m_points, 2)
            strand_uvs[cursor : cursor + nc] = uv_pts
            if do_tex_sample and texture_linear_rgb is not None and strand_colors is not None:
                strand_colors[cursor : cursor + nc] = bilinear_sample_image(
                    texture_linear_rgb,
                    uv_pts,
                    origin_bottom_left=texture_origin_bottom_left,
                )

        # Tip length jitter along tangent
        tip_jitter = rng.uniform(0.95, 1.04, size=(nc, 1)).astype(np.float32)
        tip_jitter[0] = 1.0
        if fly.any():
            tip_jitter[fly] = rng.uniform(0.92, 1.07, size=(int(fly.sum()), 1)).astype(np.float32)
        tang_ext = (tip_jitter - 1.0) * (t_grid[None, :] ** 1.5) * g["arc_length_m"] * 0.35
        pts += tang_ext[:, :, None] * g["tangents"][None, :, :]

        # Root-zeroed 3D curl-like noise
        if noise_amp_m > 0.0:
            noise_field = compute_smooth_curl_noise(pts, seed=cfg.seed + ci * 131)
            amp_per_strand = np.where(
                fly,
                noise_amp_m * rng.uniform(1.8, 2.8, size=nc),
                noise_amp_m * rng.uniform(0.65, 1.15, size=nc),
            ).astype(np.float32)
            amp_per_strand[0] = 0.0
            len_factor = float(np.clip(g["arc_length_m"] / 0.35, 0.35, 1.2))
            pts += noise_field * (amp_per_strand[:, None, None] * noise_env[None, :, None] * len_factor)

        r_var = rng.uniform(0.85, 1.15, size=(nc, 1)).astype(np.float32)
        r_var[fly] *= 0.72
        rads = rad_profile[None, :] * r_var

        positions[cursor : cursor + nc] = pts
        strand_radii[cursor : cursor + nc] = rads
        card_ids[cursor : cursor + nc] = card.island_id
        is_flyaway[cursor : cursor + nc] = fly
        cursor += nc

    # Root normals default outward from head center
    root_normals = positions[:, 0, :] - hc.astype(np.float32)[None, :]
    root_normals /= np.maximum(np.linalg.norm(root_normals, axis=1, keepdims=True), 1e-8)

    # Exact Root Snapping onto scalp_mesh (with max_root_snap_mm guard for detached ponytails)
    snapped_count = 0
    root_snap_after_max_mm = None
    if cfg.snap_roots_to_scalp and scalp_query is not None:
        roots_raw = positions[:, 0, :].astype(np.float64)
        cp_scalp, root_sdf_before, scalp_nrms, _ = scalp_query.nearest_surface(roots_raw)
        root_dists = np.abs(root_sdf_before)

        out_nrms = scalp_nrms.astype(np.float32)
        r_out = cp_scalp - hc[None, :]
        flip_rn = np.sum(out_nrms * r_out, axis=1) < 0.0
        out_nrms[flip_rn] = -out_nrms[flip_rn]
        out_nrms /= np.maximum(np.linalg.norm(out_nrms, axis=1, keepdims=True), 1e-8)

        max_snap_m = float(cfg.max_root_snap_mm) * 1e-3
        snap_mask = root_dists <= max_snap_m if max_snap_m > 0.0 else np.ones(n_total, dtype=np.bool_)
        if snap_mask.any():
            delta_root = np.zeros_like(roots_raw, dtype=np.float32)
            delta_root[snap_mask] = (cp_scalp[snap_mask] - roots_raw[snap_mask]).astype(np.float32)
            snap_decay = np.clip(1.0 - t_grid / 0.32, 0.0, 1.0) ** 2
            positions += delta_root[:, None, :] * snap_decay[None, :, None]
            positions[snap_mask, 0, :] = cp_scalp[snap_mask].astype(np.float32)
            root_normals[snap_mask] = out_nrms[snap_mask]
            snapped_count = int(snap_mask.sum())
            _, after_sd, _, _ = scalp_query.nearest_surface(positions[snap_mask, 0, :].astype(np.float64))
            root_snap_after_max_mm = round(float(np.max(np.abs(after_sd))) * 1000.0, 4)

    # Initial Head-Collider Clearance Guard
    n_pushed = 0
    margin_m = float(cfg.collider_clearance_mm) * 1e-3
    if (
        collider_mesh is not None
        and len(collider_mesh[0]) > 0
        and len(collider_mesh[1]) > 0
        and margin_m > 0.0
    ):
        head_query = TriangleMeshQuery(collider_mesh[0], collider_mesh[1])
        flat_pts = positions[:, 1:, :].reshape(-1, 3).astype(np.float64)
        bb_min = head_query.bounds_min - (margin_m + 0.01)
        bb_max = head_query.bounds_max + (margin_m + 0.01)
        in_bb = np.all((flat_pts >= bb_min) & (flat_pts <= bb_max), axis=1)
        if in_bb.any():
            cand_idx = np.nonzero(in_bb)[0]
            cp, sd, cn, _ = head_query.nearest_surface(flat_pts[cand_idx])
            viol = sd < margin_m
            if viol.any():
                v_idx = cand_idx[viol]
                flat_pts[v_idx] = cp[viol] + cn[viol] * margin_m
                n_pushed = int(viol.sum())
        positions[:, 1:, :] = flat_pts.reshape(n_total, m_points - 1, 3).astype(np.float32)

    rest_lengths = np.linalg.norm(np.diff(positions, axis=1), axis=2).astype(np.float32)
    param_mode_counts: dict[str, int] = {}
    for g in guides:
        pm = g["param_mode"]
        param_mode_counts[pm] = param_mode_counts.get(pm, 0) + 1

    elapsed = time.perf_counter() - t0
    stats = {
        "cards_count": len(guides),
        "n_strands": n_total,
        "m_points": m_points,
        "total_vertices": n_total * m_points,
        "seed": cfg.seed,
        "param_mode_counts": param_mode_counts,
        "flyaway_count": int(is_flyaway.sum()),
        "flyaway_pct": round(float(is_flyaway.mean()) * 100.0, 2),
        "snapped_roots": snapped_count,
        "root_snap_after_max_mm": root_snap_after_max_mm,
        "collider_pushed_pts": n_pushed,
        "sampled_uv_colors": bool(do_tex_sample),
        "strand_length_cm_median": round(float(np.median(rest_lengths.sum(axis=1))) * 100.0, 2),
        "elapsed_sec": round(elapsed, 3),
    }

    return {
        "positions": positions,
        "root_normals": root_normals,
        "strand_radii": strand_radii,
        "rest_lengths": rest_lengths,
        "card_ids": card_ids,
        "guide_indices": np.asarray(guide_indices, dtype=np.int32),
        "is_flyaway": is_flyaway,
        "strand_uvs": strand_uvs,
        "strand_colors": strand_colors,
        "stats": stats,
    }
