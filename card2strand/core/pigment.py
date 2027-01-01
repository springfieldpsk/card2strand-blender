"""Scene-linear pigment calibration. Input is the original, ungraded UV sample."""
from __future__ import annotations

import numpy as np


def calibrate(
    rgb: np.ndarray,
    strength: float = 1.,
    ev: float = 0.,
    saturation: float = 1.,
    regions: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    source = np.asarray(rgb, dtype=np.float32)
    if strength == 0. and ev == 0. and saturation == 1.:
        return source.copy(), 0.
    # Estimate the main dye without letting rare streaks or black texels
    # determine the global reflection response.
    sample = source.reshape(-1, 3)
    sample = sample[::max(1, len(sample)//50000)]
    sample = sample[sample.max(1) > .01]
    base = np.median(sample, axis=0) if len(sample) else np.full(3, .01, np.float32)
    base_peak = float(base.max())
    bright = float(np.clip((base_peak - .06) / .14, 0., 1.))
    chroma = np.ptp(base) / max(base_peak, 1.e-8)
    base_unit = base / max(base.sum(), 1.e-8)
    pigment = float(np.clip((chroma - .22) / .40, 0., 1.))*strength
    unit = source / np.maximum(source.sum(-1, keepdims=True), .01)
    distance = np.linalg.norm(unit - base_unit, axis=-1, keepdims=True)
    accent = np.clip((distance - .045)/.102, 0., 1.)
    # Expand chroma around the luminance axis, not a particular dye hue.
    luma = np.sum(source * np.array([.2126, .7152, .0722], np.float32), axis=-1, keepdims=True)
    sat = saturation * (1 + strength*.72*accent + .24*pigment)
    gain = (1 + .52*strength*bright - .55*pigment - .34*strength*accent) * 2.**ev
    if regions is not None and strength:
        # Reduce baked-in shading between panels sharing the same dye.
        # Keep differently coloured panels, accents and cap roots separate.
        from .regions import BACK, FRONT, SIDE
        panels = source.reshape(len(regions), -1, 3)
        medians = {}
        for key in (BACK, FRONT, SIDE):
            values = panels[regions == key]
            if len(values):
                color = np.median(values[::8], axis=(0, 1))
                if np.linalg.norm(color/max(color.sum(), .01) - base_unit) < .08:
                    medians[key] = color.mean()
        target = max(medians.values(), default=0.)
        for key, level in medians.items():
            scale = min(1.55, target / max(.01, level))
            gain.reshape(len(regions), -1)[regions == key] *= 1 + strength*(scale-1)
    # Lift intermediate channels of strongly coloured dyes, preserving
    # the extrema and keeping zero saturation achromatic.
    low, high = source.min(-1, keepdims=True), source.max(-1, keepdims=True)
    lift = (high-source)*(source-low) / np.maximum(high-low, .001)
    corrected = np.clip((luma + (source-luma + .65*pigment*lift)*sat)*gain, 0., 1.)
    return corrected, pigment
