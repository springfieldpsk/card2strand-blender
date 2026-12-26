"""Combed scalp coverage and a rigid, three-point frame on the source cards.

All fit distances are fractions of the estimated head radius. Axes in the
generator's local coordinates are X right, -Y forward, Z up.
"""
from __future__ import annotations

import numpy as np


def frame(vertices):
    """Right-handed basis at a spread-out triangle of upper scalp samples."""
    a, b, c = np.asarray(vertices, float)
    x = b - a
    z = np.cross(x, c - a)
    if np.linalg.norm(z) < 1e-10:
        raise ValueError("Crown anchors collapsed. Check the upper scalp in the bind pose.")
    x /= np.linalg.norm(x)
    z /= np.linalg.norm(z)
    return np.stack([x, np.cross(z, x), z])


def _supports(layout):
    # Prefer the fitted cap surface over roots belonging to loose length panels.
    cards = layout.cap + layout.main
    points = np.vstack([c.vertices for c in cards])
    indices = np.concatenate([c.source_indices for c in cards])
    base = sum(len(c.vertices) for c in layout.cap)
    cost = np.zeros(len(points))
    cost[base:] = .08
    anchors = []
    for target in ((-.68, -.23, .99), (.68, -.23, .99), (0, .66, 1.02)):
        distance = np.sum((points / layout.radius - target)**2, axis=1)
        anchors.append(int(np.argmin(distance + cost)))
    tri = points[anchors]
    if np.linalg.norm(np.cross(tri[1]-tri[0], tri[2]-tri[0])) < .15 * layout.radius**2:
        raise ValueError("Insufficient scalp support. Check Head Center or disable Generate Crown.")
    return indices[anchors], tri


def fit_dome(layout):
    """Fit the upper envelope while ignoring high accessories and long tails."""
    p = np.vstack([c.vertices for c in layout.main + layout.cap]) / layout.radius
    rho = np.linalg.norm(p[:, :2], axis=1)
    zone = p[(p[:, 2] > .05) & (p[:, 2] < .84) & (rho < 1.23)]
    roof = p[(rho < .60) & (p[:, 2] > .7), 2]
    # Bounded quantiles are robust on heads missing one part of their shell.
    x, y = np.percentile(abs(zone[:, :2]), 96, axis=0) if len(zone) > 8 else (.95, 1.)
    top = np.percentile(roof, 98) if len(roof) else 1.35
    return np.array([np.clip(x, .81, 1.03), np.clip(y, .87, 1.08),
                     np.clip(top, 1.09, 1.46) - .30]) * layout.radius


def comb_dome(layout, *, count, steps, seed, parting=0., loft=0.):
    """Stratified meridians with a swept part and feathered ends.

    Each lock travels from under the front roots over the fitted dome toward
    the nape. A gentle wave shared by neighbours keeps the arc coherent.
    """
    if not layout.full_head or count <= 0 or steps < 6:
        raise ValueError("A crown requires a full head and at least six points.")
    rng = np.random.default_rng(seed)
    ids, support = _supports(layout)
    radii = fit_dome(layout)
    t = np.linspace(0., 1., steps)[None, :]
    def rand():
        return rng.uniform(-1., 1., (count, 1))
    across = 2 * (np.arange(count)[:, None] + rng.random((count, 1))) / count - 1
    side = np.abs(across)
    wave = np.sin(33*across + 1.8*np.sin(8*across))
    arch = np.sin(t*np.pi)
    start = -.85 + .31*side**1.6 + .065*rand() + .045*wave
    end = 1.45 + .09*rand() + .035*wave
    phi = start + (end - start)*t
    # Above the ears the hairline is high. Behind them it dives into the
    # nape before turning up toward the rear gathering point.
    turn = np.clip((phi + .16) / .88, 0., 1.)
    turn = turn**2 * (3 - 2*turn)
    theta = across * (1.53 + 1.61*turn*side**2)
    theta += side**6 * (.035*rand() + .025*wave) * arch
    # Open the seam gradually and comb the two sides back into one another.
    theta += (parting * (1-side**2) + .055*np.tanh(14*across)) * (1-t)**1.5
    rib = np.sin(98*across + 1.7*wave + 1.2*t)
    theta += (.012*rand() + .012*wave + .046*np.sin(5*across + 4*t))*arch
    direction = np.stack([np.cos(phi)*np.sin(theta), np.sin(phi),
                          np.cos(phi)*np.cos(theta)], axis=2)
    # The root and the far tip tuck under the main layer, with no loose loops.
    depth = (1.001 + loft + .006*rand() + .003*wave + .006*arch*rand() + .0017*rib
             - (.075-.05*side)*np.exp(-(t/.12)**2) - .030*t**6)
    # Narrow the lower skull toward the neck and tuck side roots under the
    # temple panels. Leave the upper third full to bridge UV seams.
    lower = np.clip((.12-direction[..., 2])/.9, 0., 1.)
    depth -= .064*lower**1.4 + .025*side**10*(1-turn)
    p = direction * radii * depth[..., None]
    p[:, :, 2] += layout.radius * (.30 - .038 * t**3)
    tone = (.72 + .15*rand() + .08*wave + .055*rib) * (.84 + .16*np.minimum(t*6, 1))
    width = (.95 + .16*rand()) * (.24 + .76*np.minimum(t*6, 1)) * (1-.88*t**4)
    return dict(positions=p, support=support, ids=ids, width=width, tone=tone,
                local=(p - support[0]) @ frame(support).T, radii=radii)
