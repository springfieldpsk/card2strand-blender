"""Generate secondary locks on equal-topology silk curves, once at bind time.

Positions are head-local metres (+Z up, face toward -Y). The layer is used to
separate the fringe, never the UV island or card. All sampling and grouping
happens in stable curve-ID order. No frame handler or camera is involved.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np


@dataclass(frozen=True)
class StrandVolume:
    """Amplitudes are multipliers. The bundle size is a target, not a hard cut."""

    bundle_size: int = 62
    seed: int = 361
    sweep: float = 1.0
    spread: float = 1.0
    clump: float = 1.0
    stagger: float = 1.0
    wisp_fraction: float = 0.014
    radius_scale: float = 0.8
    contrast: float = 1.0
    max_shift_mm: float = 23.0
    undercoat: float = 0.25
    flyaway_scale: float = 1.0
    head_radius: float = 0.105  # metres

    def __post_init__(self) -> None:
        if type(self.bundle_size) is not int or not 2 <= self.bundle_size <= 1024:
            raise ValueError("Expected 2..1024 fibres per secondary lock")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("Seed must be a non-negative integer")
        factors = (self.sweep, self.spread, self.clump, self.stagger, self.contrast, self.flyaway_scale)
        if (
            not all(0.0 <= x <= 3.0 for x in factors)
            or not 0.0 < self.radius_scale <= 2.0
            or not 0.0 < self.max_shift_mm < np.inf
            or not 0.0 < self.head_radius < np.inf
            or not 0.0 <= self.wisp_fraction <= 0.25
            or not 0.0 <= self.undercoat <= 1.0
        ):
            raise ValueError("Invalid strand volume parameters")


class SecondaryLocks(NamedTuple):
    offset: np.ndarray  # [curves, points, 3], metres
    width: np.ndarray  # [curves, points], radius multiplier
    tone: np.ndarray  # [curves, points], linear colour multiplier
    bundle_id: np.ndarray  # [curves]
    wisps: np.ndarray  # [curves]


def _ease(x: np.ndarray | float) -> np.ndarray:
    u = np.clip(x, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1.0e-9)


def _sample(points: np.ndarray, arc: np.ndarray, u: np.ndarray) -> np.ndarray:
    # Search batched rows independently, keeping the last chord for extrapolation.
    i = np.arange(len(points))[:, None]
    stride = arc.shape[1]
    k = np.searchsorted((arc + 2 * i).ravel(), u + 2 * i, side="right") - i * stride - 1
    k = np.clip(k, 0, stride - 2)
    t = (u - arc[i, k]) / np.maximum(arc[i, k + 1] - arc[i, k], 1.0e-10)
    return points[i, k] + t[..., None] * (points[i, k + 1] - points[i, k])


def _branch(features: np.ndarray, count: int) -> np.ndarray:
    """Bisect sorted IDs in path space. Two balanced Lloyd steps soften seams."""
    rows = np.arange(len(features))
    labels = np.zeros(len(rows), dtype=np.int32)

    def split(ix: np.ndarray, n: int, start: int) -> None:
        if n <= 1:
            labels[ix] = start
            return
        f = features[ix]
        a = n // 2
        k = round(len(ix) * a / n)
        score = f[:, f.var(axis=0).argmax()]
        for _ in range(2):
            order = np.argsort(score, kind="stable")
            direction = f[order[k:]].mean(0) - f[order[:k]].mean(0)
            score = np.einsum("ij,j->i", f, direction)
        order = np.argsort(score, kind="stable")
        split(ix[order[:k]], a, start)
        split(ix[order[k:]], n - a, start + a)

    split(rows, count, 0)
    return labels


def _frame(g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Carry each lock's outward axis along its smoothed guide by parallel transport."""
    tangent = _unit(np.gradient(g, axis=1))
    mid = round(g.shape[1] * 0.52)
    outward = g[:, mid].copy()
    outward[:, 2] = np.maximum(outward[:, 2], 0.0)
    t = tangent[:, mid]

    def flatten(q: np.ndarray, axis: np.ndarray) -> np.ndarray:
        return q - (q * axis).sum(1, keepdims=True) * axis

    start = flatten(outward, t)
    weak = np.linalg.norm(start, axis=1) < 1.0e-5
    start[weak] = flatten(np.eye(3)[np.argmin(np.abs(t[weak]), axis=1)], t[weak])
    normal = np.empty_like(g)
    normal[:, mid] = _unit(start)
    for step in (-1, 1):
        for j in range(mid + step, len(g[0]) if step > 0 else -1, step):
            prev, curr, axis = tangent[:, j - step], tangent[:, j], normal[:, j - step]
            v = prev + curr
            # Double reflection, with a finite fallback for reversing guides.
            h = np.maximum((v * v).sum(1, keepdims=True), 1.0e-10)
            normal[:, j] = _unit(axis - 2 * v * ((v * axis).sum(1, keepdims=True) / h))
    return normal, np.cross(tangent, normal)


def _volume(
    q: np.ndarray,
    spec: StrandVolume,
    layers: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n, m, _ = q.shape
    ref_scale = spec.head_radius / 0.105
    arc = np.pad(np.linalg.norm(np.diff(q, axis=1), axis=2).cumsum(1), ((0, 0), (1, 0)))
    length = arc[:, -1:].copy()
    arc /= np.maximum(length, 0.001 * ref_scale)
    lin = np.linspace(0.0, 1.0, m)[None, :]
    aligned = _sample(q, arc, lin)
    # Use actual trajectories, including length, rather than atlas strip IDs.
    feat = aligned[:, np.rint(np.array([0.27, 0.52, 0.77, 0.975]) * (m - 1)).astype(int)]
    feat = (feat * np.array([0.48, 1.0, 1.0, 0.84])[None, :, None]).reshape(n, -1)
    count = max(1, round(n / spec.bundle_size))
    labels = _branch(feat, count)
    group = np.zeros((count, m, 3))
    np.add.at(group, labels, aligned)
    group /= np.bincount(labels)[:, None, None]
    # Travel in families of about six secondary locks. Members share the
    # long bend, but retain separate roll, pigment and free-end direction.
    parent = _branch(group[:, [m // 3, 2 * m // 3, -1]].reshape(count, -1), max(1, round(count / 6)))
    for _ in range(2):
        group[:, 1:-1] = 0.5 * group[:, 1:-1] + 0.25 * (group[:, :-2] + group[:, 2:])
    axis, side = _frame(group / ref_scale)
    center = group[labels]
    axis, side = axis[labels], side[labels]
    t = lin
    length_factor = np.clip(length / (150.0 * ref_scale), 0.35, 3.15)
    amp = length_factor**0.87
    tip = _ease((t - 0.57) / 0.43)
    enter = _ease((t - 0.07) / 0.36)

    def varied(index: np.ndarray, dims: int) -> list[np.ndarray]:
        return [x[:, None] for x in rng.uniform(-1.0, 1.0, size=(dims, index.max() + 1))[:, index]]

    p, angle, hue, turn, lift = varied(parent[labels], 5)
    roll, wave, curl, height, dye, cut, bias = varied(labels, 7)
    phase = (p + 0.6) * np.pi + (6.5 + angle * 2.5) * t
    lock = (roll + 0.8) * np.pi + (8.8 + wave * 3.3) * t
    # Eccentric sub-locks with a slow twist. Each follows its neighbours,
    # then splits into its own direction as it approaches the free end.
    drift = 1.34 * np.sin(phase) + 0.96 * np.sin(lock) + 0.54 * turn + 1.58 * curl * tip
    rise = 0.77 + 0.81 * np.cos(phase) + 0.84 * np.cos(lock) + 0.64 * height + 0.5 * lift
    # Compute the clump limit and all lateral offsets in reference millimetres.
    pull = (center - aligned) / ref_scale
    clump = (0.16 + 0.33 * tip + 0.07 * bias) * spec.clump
    close = np.maximum(np.linalg.norm(pull, axis=2) / amp, 1.0e-6)
    clump = clump * np.minimum(1.0, 3.65 / close)
    # Round flat sections, with a coherent inner layer and a few long wisps.
    x, y, w, end, grain, size, free = varied(np.arange(n), 7)
    loose = (free < 2 * spec.wisp_fraction - 1) | ((layers[:, None] == 2) & (free < 0.25))
    roll_f = (1.2 * t - 0.4) * roll + 0.52 * turn
    a = 1.05 * (x * np.cos(roll_f) + y * np.sin(roll_f))
    b = 1.05 * (y * np.cos(roll_f) - x * np.sin(roll_f))
    halo = loose * (1.4 + 1.4 * size) * np.sin(np.pi * (0.70 + 0.19 * grain) * t) ** 2
    a = a * (1.0 - 0.48 * tip) + 0.26 * np.sin(w * 4 + t * 11.0 + end) + 2.0 * halo * w
    b = b * (1.0 - 0.48 * tip) + 0.26 * np.cos(w * 4 + t * 11.0 + end) + 1.6 * halo
    d = (spec.sweep * drift + spec.spread * a) * amp + clump * np.sum(pull * side, axis=2)
    h = (spec.sweep * rise + spec.spread * b) * amp + clump * np.sum(pull * axis, axis=2)
    # Keep a spreading underlayer through the back of the head to bridge panel seams.
    fill = (
        (free > 1.0 - 2.0 * spec.undercoat)
        * _ease((aligned[..., 1] - 10.0 * ref_scale) / (55.0 * ref_scale))
        * _ease((aligned[..., 2] + 186.0 * ref_scale) / (96.0 * ref_scale))
    )
    base = (2.15 * np.sin(3.8 * t + 3.3 * x) + 1.65 * y) * amp
    d += (base - d) * fill
    h += ((0.83 * grain + 0.45 * np.sin(5.4 * t + 4.0 * x) - 0.12) * amp - h) * fill
    # Staggered fine strands cross the main sections, with both ends close to the bundle.
    accent = loose | ((free > -1 + 2 * spec.wisp_fraction) & (free < -1 + 3.0 * spec.wisp_fraction))
    ease = np.sin(np.pi * (t ** (1.02 + 0.38 * end))) ** 2
    release = amp * accent * ease * spec.flyaway_scale
    d += (3.4 * np.sin((w + 0.8) * np.pi + 3.9 * t) + 4.2 * x) * release
    h += (3.1 + 2.2 * y) * release
    raw = (side * d[..., None] + axis * h[..., None]) * enter[..., None] * ref_scale
    # Length variation is sampled along the original spline, preserving curl.
    extra = 0.042 * cut + 0.014 * end + 0.010 * w - 0.012 - 0.016 * (layers[:, None] == 1)
    shift = np.clip(extra, -0.098, 0.041) * spec.stagger
    raw_arc = _sample(raw, np.broadcast_to(lin, arc.shape), arc)
    target = _sample(q, arc, arc + arc**2.6 * shift)
    delta = raw_arc + target - q
    taper = _ease((arc - 0.51) / 0.48)
    radius = (
        (spec.radius_scale * (1.0 + 0.17 * size) * (1.0 - 0.09 * taper))
        * (1.0 - 0.36 * accent)
        * (1.0 + 0.22 * fill)
    )
    shade = 0.13 * grain + 0.056 * hue + 0.148 * dye + 0.035 * height
    tone = np.clip(
        1.0 + spec.contrast * (shade - 0.108 - 0.038 * tip) - 0.245 * fill + 0.10 * accent, 0.27, 1.58
    )
    return delta, radius, tone, labels, accent[:, 0]


def volume_offsets(
    points: np.ndarray,
    spec: StrandVolume,
    *,
    layers: np.ndarray | None = None,
    curve_ids: np.ndarray | None = None,
    protection: np.ndarray | None = None,
) -> SecondaryLocks:
    """Bind a volumetric groom without changing roots, order or topology.

    Layers 0/1/2 identify the fringe (underlying, overlay, fine). Negative
    layers belong to the main lengths. Protection is per point in [0, 1].
    Two neighbours of the root stay fixed through the live two-pass blur.
    """
    q = np.asarray(points, dtype=float) * 1000.0
    if q.ndim != 3 or q.shape[2] != 3 or not len(q) or q.shape[1] < 6 or not np.isfinite(q).all():
        raise ValueError("Expected finite [strands, >=6 samples, 3] coordinates")
    n, m, _ = q.shape
    ids = np.arange(n) if curve_ids is None else np.asarray(curve_ids)
    layers = np.full(n, -1, dtype=np.int32) if layers is None else np.asarray(layers)
    if any(a.shape != (n,) or a.dtype.kind not in "iu" for a in (layers, ids)) or len(np.unique(ids)) != n:
        raise ValueError("Expected a unique integer ID and an integer layer per strand")
    seg = np.linalg.norm(np.diff(q, axis=1), axis=2)
    if np.any(seg < 1.0e-6 * (spec.head_radius / 0.105)):
        raise ValueError("Collapse coincident control points before binding")
    mask = _ease((np.arange(m, dtype=float) - 2) / 3)[None, :]
    if protection is not None:
        keep = np.asarray(protection, dtype=float)
        if keep.shape != (n, m) or not np.isfinite(keep).all():
            raise ValueError("Expected a finite protection field per control point")
        mask = mask * (1.0 - np.clip(keep, 0.0, 1.0))
    order = np.argsort(ids)
    rng = np.random.default_rng(spec.seed)
    delta = np.zeros_like(q)
    labels = np.full(n, -1, dtype=np.int32)
    loose = np.zeros(n, bool)
    width = np.ones((n, m))
    tone = np.ones_like(width)
    start = 0
    for selected in (layers >= 0, layers < 0):
        ix = order[selected[order]]
        if not len(ix):
            continue
        delta[ix], width[ix], tone[ix], groups, loose[ix] = _volume(q[ix], spec, layers[ix], rng)
        labels[ix] = groups + start
        start += int(groups.max()) + 1
    delta *= mask[..., None]
    diff = np.linalg.norm(np.diff(delta, axis=1), axis=2)
    ratio = (diff / np.maximum(seg, 1.0e-8)).max(1)
    scale = np.minimum(1.0, 0.62 / np.maximum(ratio, 1.0e-9))
    bound = np.linalg.norm(delta, axis=2).max(1)
    scale = np.minimum(scale, spec.max_shift_mm / np.maximum(bound, 1.0e-9))
    delta *= scale[:, None, None]
    return SecondaryLocks(delta * 0.001, 1.0 + mask * (width - 1.0), 1.0 + mask * (tone - 1.0), labels, loose)


def project_volume(
    delta: np.ndarray,
    normal: np.ndarray,
    side: np.ndarray,
    tangent: np.ndarray,
    maximum: float,
) -> np.ndarray:
    """Express XYZ offsets in the Surface Follow basis (unit N, B=N×T, T).

    N and T need not be perpendicular. Bound the worst-case shift even if
    they rotate toward one another, with one scale per strand to avoid
    kinks at adjacent samples. Fade ill-conditioned directions to zero.
    """

    def dot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.einsum("...k,...k->...", a, b)

    if not 0 < maximum < np.inf:
        raise ValueError("Expected a positive displacement budget in metres")
    nt = dot(normal, tangent)
    n, t = dot(normal, delta), dot(tangent, delta)
    det = 1.0 - nt * nt
    den = np.maximum(det, 1.0e-5)
    v = np.stack(((n - nt * t) / den, dot(side, delta), (t - nt * n) / den), axis=2)
    bound = np.hypot(np.abs(v[:, :, 0]) + np.abs(v[:, :, 2]), v[:, :, 1]).max(1)
    limit = np.minimum(1.0, maximum / np.maximum(bound, 1.0e-9))
    limit *= np.min(np.where(dot(delta, delta) > 0.0, _ease((det - 0.015) / 0.15), 1.0), axis=1)
    reliable = np.minimum.reduce([dot(vv, vv) for vv in (normal, side, tangent)]) > 0.99
    limit *= np.all(reliable | (dot(delta, delta) == 0), axis=1)
    return v * limit[:, None, None]
