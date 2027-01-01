"""Core Card-to-Strand volumetric hair generator (pure NumPy, zero external deps).

Extracts Bishop-framed centerline guides (via ``card_guide``), scatters
concentric Halton elliptical cross-sections with subclump tip convergence,
root-zeroed curl noise, optional barycentric UV color sampling, scalp root
snapping, and collider clearance guards.
"""
from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any

import numpy as np

from .card_guide import extract_card_guide as extract_card_guide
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


def _allocate_card_counts(guides: list[dict[str, Any]], n_strands: int) -> np.ndarray:
    """Allocate strand counts across cards proportionally to sqrt(area * width)."""
    weights = np.array(
        [max(np.sqrt(g["area_m2"] * max(g["median_width_m"], 0.01)), 1e-4) for g in guides],
        dtype=np.float64,
    )
    weights /= weights.sum()
    n_target = max(len(guides) * 4, int(n_strands))
    counts = np.maximum(np.round(weights * n_target).astype(int), 4)
    diff = int(n_target - counts.sum())
    if diff != 0:
        order = np.argsort(-weights)
        for k in range(abs(diff)):
            idx = int(order[k % len(order)])
            counts[idx] = max(4, counts[idx] + (1 if diff > 0 else -1))
    return counts


def _build_disk_and_flyaways(
    nc: int,
    ci: int,
    g: dict[str, Any],
    cfg: GenerationConfig,
    t_grid: np.ndarray,
    clump_env: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate clumped Halton disk offsets and flyaway mask for one card."""
    disk = sample_halton_disk(nc, rng, offset=1 + ci * 97)
    disk[0] = (0.0, 0.0)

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
        fly, cfg.clump_strength * 0.20, cfg.clump_strength * rng.uniform(0.78, 1.0, size=nc)
    ).astype(np.float32)
    mix = np.clip(c_str[:, None] * clump_env[None, :], 0.0, 0.96)
    eff_disk = disk[:, None, :] * (1.0 - mix[:, :, None]) + target_disk[:, None, :] * mix[:, :, None]

    if fly.any():
        fly_scale = np.ones((nc, 1, 1), dtype=np.float32)
        fly_scale[fly] = rng.uniform(1.18, 1.48, size=(int(fly.sum()), 1, 1)).astype(np.float32)
        eff_disk *= fly_scale
        eff_disk[fly, :, 1] += 0.25 * t_grid[None, :]

    return eff_disk, fly


def _sample_card_strand_uvs(
    card: CardMesh,
    pts: np.ndarray,
    nc: int,
    m_points: int,
    texture_linear_rgb: np.ndarray | None,
    texture_origin_bottom_left: bool,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Sample exact barycentric UVs (and optional linear RGB colors) onto strand points."""
    assert card.uvs is not None
    card_query = TriangleMeshQuery(card.vertices, card.faces)
    uv_pts = card_query.sample_barycentric_uvs(pts.reshape(-1, 3), card.uvs).reshape(nc, m_points, 2)
    if texture_linear_rgb is None:
        return uv_pts, None
    colors = bilinear_sample_image(texture_linear_rgb, uv_pts, origin_bottom_left=texture_origin_bottom_left)
    return uv_pts, colors


def _apply_tip_jitter_and_noise(
    pts: np.ndarray,
    fly: np.ndarray,
    g: dict[str, Any],
    cfg: GenerationConfig,
    t_grid: np.ndarray,
    noise_env: np.ndarray,
    noise_amp_m: float,
    ci: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply tangent tip-length jitter and root-zeroed multi-octave curl noise."""
    nc = len(pts)
    tip_jitter = rng.uniform(0.95, 1.04, size=(nc, 1)).astype(np.float32)
    tip_jitter[0] = 1.0
    if fly.any():
        tip_jitter[fly] = rng.uniform(0.92, 1.07, size=(int(fly.sum()), 1)).astype(np.float32)
    tang_ext = (tip_jitter - 1.0) * (t_grid[None, :] ** 1.5) * g["arc_length_m"] * 0.35
    pts += tang_ext[:, :, None] * g["tangents"][None, :, :]

    if noise_amp_m > 0.0:
        noise_field = compute_smooth_curl_noise(pts, seed=cfg.seed + ci * 131)
        amp_per_strand = np.where(
            fly, noise_amp_m * rng.uniform(1.8, 2.8, size=nc), noise_amp_m * rng.uniform(0.65, 1.15, size=nc)
        ).astype(np.float32)
        amp_per_strand[0] = 0.0
        len_factor = float(np.clip(g["arc_length_m"] / 0.35, 0.35, 1.2))
        pts += noise_field * (amp_per_strand[:, None, None] * noise_env[None, :, None] * len_factor)
    return pts


@dataclass
class _ScatterResult:
    positions: np.ndarray
    strand_radii: np.ndarray
    card_ids: np.ndarray
    is_flyaway: np.ndarray
    guide_indices: list[int]
    strand_uvs: np.ndarray | None
    strand_colors: np.ndarray | None
    do_tex_sample: bool


def _scatter_card_strands(
    cards: list[CardMesh],
    guides: list[dict[str, Any]],
    counts: np.ndarray,
    cfg: GenerationConfig,
    t_grid: np.ndarray,
    rng: np.random.Generator,
    texture_linear_rgb: np.ndarray | None,
    texture_origin_bottom_left: bool,
) -> _ScatterResult:
    """Scatter volumetric strands across all cards preserving exact per-card RNG order."""
    n_total, m_points = int(counts.sum()), len(t_grid)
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
        guide_indices.append(cursor)
        eff_disk, fly = _build_disk_and_flyaways(nc, ci, g, cfg, t_grid, clump_env, rng)

        lat_off = eff_disk[:, :, 0] * g["half_widths"][None, :]
        nrm_off = (eff_disk[:, :, 1] + 0.18) * (g["half_thicknesses"] * float(cfg.thickness_scale))[None, :]
        pts = (
            g["centerline"][None, :, :]
            + lat_off[:, :, None] * g["binormals"][None, :, :]
            + nrm_off[:, :, None] * g["normals"][None, :, :]
        )

        # Sample exact UVs on source card BEFORE curl noise so texture streaks stay locked
        if do_uv_sample and card.uvs is not None and strand_uvs is not None:
            tex = texture_linear_rgb if do_tex_sample else None
            uv_pts, colors = _sample_card_strand_uvs(card, pts, nc, m_points, tex, texture_origin_bottom_left)
            strand_uvs[cursor : cursor + nc] = uv_pts
            if colors is not None and strand_colors is not None:
                strand_colors[cursor : cursor + nc] = colors

        pts = _apply_tip_jitter_and_noise(pts, fly, g, cfg, t_grid, noise_env, noise_amp_m, ci, rng)
        r_var = rng.uniform(0.85, 1.15, size=(nc, 1)).astype(np.float32)
        r_var[fly] *= 0.72
        positions[cursor : cursor + nc] = pts
        strand_radii[cursor : cursor + nc] = rad_profile[None, :] * r_var
        card_ids[cursor : cursor + nc] = card.island_id
        is_flyaway[cursor : cursor + nc] = fly
        cursor += nc

    return _ScatterResult(
        positions, strand_radii, card_ids, is_flyaway, guide_indices, strand_uvs, strand_colors, do_tex_sample
    )


def _apply_scalp_snap(
    positions: np.ndarray,
    root_normals: np.ndarray,
    scalp_query: TriangleMeshQuery | None,
    hc: np.ndarray,
    t_grid: np.ndarray,
    cfg: GenerationConfig,
) -> tuple[int, float | None]:
    """Snap strand roots within max_root_snap_mm smoothly onto the scalp mesh."""
    if not (cfg.snap_roots_to_scalp and scalp_query is not None):
        return 0, None
    roots_raw = positions[:, 0, :].astype(np.float64)
    cp_scalp, root_sdf_before, scalp_nrms, _ = scalp_query.nearest_surface(roots_raw)
    root_dists = np.abs(root_sdf_before)

    out_nrms = scalp_nrms.astype(np.float32)
    r_out = cp_scalp - hc[None, :]
    flip_rn = np.sum(out_nrms * r_out, axis=1) < 0.0
    out_nrms[flip_rn] = -out_nrms[flip_rn]
    out_nrms /= np.maximum(np.linalg.norm(out_nrms, axis=1, keepdims=True), 1e-8)

    max_snap_m = float(cfg.max_root_snap_mm) * 1e-3
    snap_mask = root_dists <= max_snap_m if max_snap_m > 0.0 else np.ones(len(positions), dtype=np.bool_)
    if not snap_mask.any():
        return 0, None

    delta_root = np.zeros_like(roots_raw, dtype=np.float32)
    delta_root[snap_mask] = (cp_scalp[snap_mask] - roots_raw[snap_mask]).astype(np.float32)
    snap_decay = np.clip(1.0 - t_grid / 0.32, 0.0, 1.0) ** 2
    positions += delta_root[:, None, :] * snap_decay[None, :, None]
    positions[snap_mask, 0, :] = cp_scalp[snap_mask].astype(np.float32)
    root_normals[snap_mask] = out_nrms[snap_mask]
    _, after_sd, _, _ = scalp_query.nearest_surface(positions[snap_mask, 0, :].astype(np.float64))
    return int(snap_mask.sum()), round(float(np.max(np.abs(after_sd))) * 1000.0, 4)


def _apply_collider_clearance(
    positions: np.ndarray,
    collider_mesh: tuple[np.ndarray, np.ndarray] | None,
    clearance_mm: float,
) -> int:
    """Push interior strand points outward to maintain minimum collider clearance."""
    margin_m = float(clearance_mm) * 1e-3
    if collider_mesh is None or len(collider_mesh[0]) == 0 or len(collider_mesh[1]) == 0 or margin_m <= 0.0:
        return 0

    head_query = TriangleMeshQuery(collider_mesh[0], collider_mesh[1])
    n_total, m_points, _ = positions.shape
    flat_pts = positions[:, 1:, :].reshape(-1, 3).astype(np.float64)
    bb_min = head_query.bounds_min - (margin_m + 0.01)
    bb_max = head_query.bounds_max + (margin_m + 0.01)
    in_bb = np.all((flat_pts >= bb_min) & (flat_pts <= bb_max), axis=1)
    n_pushed = 0
    if in_bb.any():
        cand_idx = np.nonzero(in_bb)[0]
        cp, sd, cn, _ = head_query.nearest_surface(flat_pts[cand_idx])
        viol = sd < margin_m
        if viol.any():
            v_idx = cand_idx[viol]
            flat_pts[v_idx] = cp[viol] + cn[viol] * margin_m
            n_pushed = int(viol.sum())
    positions[:, 1:, :] = flat_pts.reshape(n_total, m_points - 1, 3).astype(np.float32)
    return n_pushed


def _build_generation_stats(
    guides: list[dict[str, Any]],
    rest_lengths: np.ndarray,
    is_flyaway: np.ndarray,
    cfg: GenerationConfig,
    n_total: int,
    m_points: int,
    snapped_count: int,
    root_snap_after_max_mm: float | None,
    n_pushed: int,
    do_tex_sample: bool,
    elapsed_sec: float,
) -> dict[str, Any]:
    """Assemble summary statistics dictionary for a completed generation run."""
    param_mode_counts: dict[str, int] = {}
    for g in guides:
        pm = g["param_mode"]
        param_mode_counts[pm] = param_mode_counts.get(pm, 0) + 1
    return {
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
        "elapsed_sec": round(elapsed_sec, 3),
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

    scalp_index: PointCloudIndex | None = None
    scalp_query: TriangleMeshQuery | None = None
    if scalp_mesh is not None and len(scalp_mesh[0]) > 0 and len(scalp_mesh[1]) > 0:
        scalp_index = PointCloudIndex(scalp_mesh[0])
        scalp_query = TriangleMeshQuery(scalp_mesh[0], scalp_mesh[1])

    m_points = max(4, int(cfg.points_per_strand))
    guides = [
        extract_card_guide(
            card=card, scalp_index=scalp_index, head_center=hc, m_points=m_points,
            ignore_uv=cfg.ignore_uv, thickness_hint_m=card.sculpted_thickness_m,
        )
        for card in cards
    ]
    counts = _allocate_card_counts(guides, cfg.n_strands)
    n_total = int(counts.sum())
    t_grid = np.linspace(0.0, 1.0, m_points, dtype=np.float32)

    scat = _scatter_card_strands(
        cards, guides, counts, cfg, t_grid, rng, texture_linear_rgb, texture_origin_bottom_left
    )
    root_normals = scat.positions[:, 0, :] - hc.astype(np.float32)[None, :]
    root_normals /= np.maximum(np.linalg.norm(root_normals, axis=1, keepdims=True), 1e-8)

    snapped_count, root_snap_after_max_mm = _apply_scalp_snap(
        scat.positions, root_normals, scalp_query, hc, t_grid, cfg
    )
    n_pushed = _apply_collider_clearance(scat.positions, collider_mesh, cfg.collider_clearance_mm)
    rest_lengths = np.linalg.norm(np.diff(scat.positions, axis=1), axis=2).astype(np.float32)
    stats = _build_generation_stats(
        guides, rest_lengths, scat.is_flyaway, cfg, n_total, m_points,
        snapped_count, root_snap_after_max_mm, n_pushed, scat.do_tex_sample, time.perf_counter() - t0,
    )
    return {
        "positions": scat.positions,
        "root_normals": root_normals,
        "strand_radii": scat.strand_radii,
        "rest_lengths": rest_lengths,
        "card_ids": scat.card_ids,
        "guide_indices": np.asarray(scat.guide_indices, dtype=np.int32),
        "is_flyaway": scat.is_flyaway,
        "strand_uvs": scat.strand_uvs,
        "strand_colors": scat.strand_colors,
        "stats": stats,
    }
