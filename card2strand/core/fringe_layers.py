"""Sculpt and tone small bundles on the front of a neutral silk groom.

A transverse coordinate is sampled along the resting strand. Every control
point then sees the same ridge, even when the hair curves around an eye.
The result is a one-time edit to geometry, radii and linear albedo. No
projection, shading-time noise, or frame-dependent selection is involved.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .strand_volume import _ease


@dataclass(frozen=True)
class FringeLayers:
    """Distances in metres about the head anchor, face towards -Y and Z up."""

    tip_min: tuple[float, float, float]
    tip_max: tuple[float, float, float]
    pitch: float = .004
    height: float = .0018
    sweep: float = .0026
    stagger: float = .0017
    wisps: float = .045
    start: float = .18
    radius: float = 1.
    tip_body: float = .5
    brightness: float = 1.
    contrast: float = .4
    fuzz: float = .5
    max_shift: float = .005
    seed: int = 317
    head_radius: float = .105

    def __post_init__(self) -> None:
        lo, hi = np.asarray(self.tip_min), np.asarray(self.tip_max)
        if lo.shape != (3,) or hi.shape != (3,) or not np.all(lo < hi):
            raise ValueError("Expected two ordered tip bounds")
        params = [
            self.pitch, self.height, self.sweep, self.stagger, self.wisps,
            self.start, self.radius, self.tip_body, self.brightness, self.contrast,
            self.fuzz, self.max_shift,
        ]
        if not np.isfinite(np.r_[lo, hi, params]).all() or not (
            self.pitch > 0 and min(self.height, self.sweep, self.stagger) >= 0
            and 0 <= self.wisps <= 1 and 0 <= self.start < 1 and self.radius > 0
            and 0 <= self.tip_body <= 2 and self.brightness > 0 and 0 <= self.contrast <= 1
            and 0 <= self.fuzz <= 1 and self.max_shift > 0 and type(self.seed) is int and self.seed >= 0
            and 0. < self.head_radius < np.inf
        ):
            raise ValueError("Invalid fringe dimensions, color, or sampling settings")


def _sample(xyz: np.ndarray, t: np.ndarray, u: float) -> np.ndarray:
    """Linear interpolation at a fixed arc fraction for each individual curve."""
    end = np.minimum(np.sum(t < u, axis=1), t.shape[1] - 1)
    rows = np.arange(len(t))
    a, b = t[rows, end - 1], t[rows, end]
    blend = ((u - a) / np.maximum(b - a, 1.e-12))[:, None]
    return (1 - blend) * xyz[rows, end - 1] + blend * xyz[rows, end]


def layer_fringe(
    points: np.ndarray,
    spec: FringeLayers,
    *,
    curve_ids: np.ndarray | None = None,
    protection: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return XYZ offset, radius and albedo factors, fuzz and layer IDs (-1 outside).

    IDs 0, 1, 2 refer to foundation, raised ribs and individual wisps.
    A protection of 1 preserves geometry, thickness and color at a point.
    """
    xyz = np.asarray(points)
    if xyz.ndim != 3 or xyz.shape[2] != 3 or xyz.shape[1] < 3 or not np.isfinite(xyz).all():
        raise ValueError("Expected finite [curves, steps >= 3, 3] coordinates")
    n, steps, _ = xyz.shape
    ids = np.arange(n) if curve_ids is None else np.asarray(curve_ids)
    if ids.shape != (n,) or ids.dtype.kind not in 'iu' or len(np.unique(ids)) != n:
        raise ValueError("Expected distinct integer curve IDs")
    if protection is not None:
        protection = np.asarray(protection)
        if protection.shape != (n, steps) or not np.isfinite(protection).all():
            raise ValueError("Expected finite point protection")
    delta = np.zeros_like(xyz, dtype=np.float64)
    radius, color = np.ones((2, n, steps))
    fuzz = np.zeros((n, steps), np.float32)
    layer = np.full(n, -1, np.int32)
    inv_scale = .105 / spec.head_radius
    tips = xyz[:, -1]
    chosen = np.all((tips >= spec.tip_min) & (tips < spec.tip_max), axis=1)
    rows = np.flatnonzero(chosen & (tips[:, 2] < xyz[:, 0, 2] - 1.e-5 / inv_scale))
    if protection is not None:
        rows = rows[np.any(protection[rows] < 1, axis=1)]
    if not len(rows):
        return delta, radius, color, fuzz, layer

    rows = rows[np.argsort(ids[rows])]
    q = xyz[rows].astype(np.float64)
    arc = np.linalg.norm(np.diff(q, axis=1), axis=2).cumsum(axis=1)
    length = arc[:, -1:]
    t = np.pad(arc / length, ((0, 0), (1, 0)))
    mid, low = _sample(q, t, .46), _sample(q, t, .72)
    # Local frame at the middle of each lock. Use one direction per curve
    # to avoid sign flips on sharply folded ends.
    forward = np.column_stack((np.clip(mid[:, 0] * (7. * inv_scale), -.7, .7), -np.ones(len(mid)),
                               np.clip(mid[:, 2] * (4. * inv_scale), 0., .4)))
    forward /= np.linalg.norm(forward, axis=1, keepdims=True)
    tangent = low - mid
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1.e-10 / inv_scale)
    across = np.cross(forward, tangent)
    across /= np.maximum(np.linalg.norm(across, axis=1, keepdims=True), 1.e-10)
    x = (.68 * mid + .32 * low) @ np.array([1., .19, .12])
    phase = (x / spec.pitch + .21 * np.sin(x / (.87 * spec.pitch)))[:, None] * (2 * np.pi)
    ridge = .5 + .5 * np.cos(phase)
    grain = np.sin(phase * 2.71 + .48 * np.sin(phase))
    rng = np.random.default_rng(spec.seed)
    fly, variation, arc_bias, edge = rng.uniform(-1, 1, size=(4, len(rows), 1))
    fine = fly < (2 * spec.wisps - 1)
    layer[rows] = np.where(fine, 2, (ridge > .55).astype(int)).ravel()

    u = np.clip((t - spec.start) / (1. - spec.start), 0., 1.)
    w = _ease(u / .53)
    if protection is not None:
        w *= 1. - np.clip(protection[rows], 0., 1.)
    arch = np.sin(u * np.pi)
    lift = spec.height * (.24 + .56 * arch + .2 * u) * (
        .11 + .86 * ridge**1.6 + .12 * grain + .14 * variation + fine * .90)
    roll = -.062 * spec.pitch * np.sin(phase) * (.7 * arch + .3 * u)
    roll += spec.sweep * (.16 + .84 * fine) * (edge * u**1.4 + arc_bias * .57 * arch)
    extension = spec.stagger * (ridge - .5 + .36 * arc_bias + .42 * fine * edge) * u**2
    move = (lift[:, :, None] * forward[:, None] + roll[:, :, None] * across[:, None]
            + extension[:, :, None] * tangent[:, None])
    limit = np.minimum(spec.max_shift, .07 * length)
    factor = limit / np.maximum(limit, np.linalg.norm(move, axis=2))
    delta[rows] = move * (factor * w)[:, :, None]

    # A narrow raised filament catches light. A broader dimmer bed remains
    # underneath. Keep the original needle point at the very end.
    body = _ease((t - .64) / .31) * _ease((1. - t) / .065)
    width = spec.radius * (1. + spec.tip_body * body) * (
        1.02 + .17 * variation + .1 * grain - .36 * fine)
    radius[rows] = 1. + (width - 1.) * w
    tone = 1.13 * (ridge - .5) + .58 * grain + .44 * variation + .23 * fine
    albedo = spec.brightness * np.exp(spec.contrast * tone)
    color[rows] = 1. + (albedo - 1.) * w
    fuzz[rows] = (spec.fuzz * np.choose(layer[rows], [.06, .46, 1.])[:, None]
                  * t**.66 * w)
    return delta, radius, color, fuzz, layer
