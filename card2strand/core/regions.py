"""Geometry-only filtering and sampling budgets, in a Z-up, -Y forward head frame."""
from collections import deque
from dataclasses import dataclass, field
import numpy as np

from .color_sampling import bilinear_sample_image
from .isoline import NoOpenPaths, trace_isolines

BACK, FRONT, SIDE, ACCENT, CROWN = range(5)
REGIONS = ("back", "bangs", "sides", "accent", "crown")


@dataclass
class Layout:
    radius: float
    full_head: bool
    main: list
    cap: list
    regions: dict
    excluded: dict
    underlay: set
    lower_back: set = field(default_factory=set)


def estimate_origin(points, face_points=None):
    """Estimate from upper hair, using face bounds only if the depth falls outside."""
    p = np.asarray(points, float)
    lo, hi = np.percentile(p, [1, 99.5], axis=0)
    upper = p[p[:, 2] >= hi[2] - .32 * (hi[2] - lo[2])]
    if len(upper) < 16:
        return None
    left, right = np.percentile(upper[:, 0], [2, 98])
    radius = (right - left) * .55
    if radius < 1e-6 or np.ptp(upper[:, 1]) < radius:
        return None
    origin = np.array([.5 * (left + right), np.percentile(upper[:, 1], 3) + .88 * radius,
                       hi[2] - 1.35 * radius])
    if face_points is not None and len(face_points) >= 8:
        face = np.asarray(face_points, float)
        f_lo, f_hi = face.min(0), face.max(0)
        if origin[1] > f_hi[1] or origin[1] < f_lo[1]:
            # Swept-back hair may leave the entire forehead exposed.
            width, depth, height = f_hi - f_lo
            half_width = .5 * width
            origin[1] = np.clip(f_lo[1] + .88 * half_width, f_lo[1] + .25 * depth, f_hi[1])
            origin[2] = np.clip(origin[2], f_lo[2] + .35 * height, f_hi[2] - .15 * height)
    return origin


def _near_vertices(a, b, distance):
    """Test exact vertex proximity without a full pairwise array for dense cards."""
    lo, hi = b.min(0) - distance, b.max(0) + distance
    a = a[((a > lo) & (a < hi)).all(1)]
    for i in range(0, len(a), 128):
        for j in range(0, len(b), 128):
            delta = a[i:i+128, None] - b[j:j+128]
            if (np.einsum("ijk,ijk->ij", delta, delta) < distance**2).any():
                return True
    return False


def _hanging_back_ids(cards, main, regions, excluded, r):
    """Find low chains attached to rear locks that extend the groom's reach."""
    main_lo_z = min(float(c.vertices[:, 2].min()) / r for c in main)
    points, bands, deep = {}, {}, set()
    for c in cards:
        key = c.island_id
        if excluded.get(key) != "low" or len(c.faces) < 8:
            continue
        p = c.vertices / r
        lo, hi = p.min(0), p.max(0)
        height = hi[2] - lo[2]
        if (height < .45 and c.length_m < .50*r) or hi[1] <= .35 or lo[2] >= -1.20:
            continue
        root = p[p[:, 2] >= hi[2] - .15*height].mean(0)
        if np.linalg.norm(root[:2]) < .55:
            continue
        points[key] = p
        bands[key] = p[p[:, 2] >= hi[2] - .25*height]
        if float(c.vertices[:, 2].min()) / r < main_lo_z - .65:
            deep.add(key)
    if not deep:
        return set()

    seeds = {c.island_id: c.vertices / r for c in main if regions[c.island_id] == BACK}
    points.update(seeds)
    tops = {key: p[:, 2].max() for key, p in points.items()}

    def flood(starts, candidates, *, downward):
        queue = deque(starts)
        remaining = candidates - set(starts)
        while queue and remaining:
            active = queue.popleft()
            for key in remaining.copy():
                if downward and tops[key] > tops[active] + .15:
                    continue
                target = bands[key] if downward else points[key]
                if _near_vertices(points[active], target, .38):
                    remaining.remove(key)
                    queue.append(key)
        return candidates - remaining

    attached = flood(seeds, set(bands), downward=True)
    # Flood back from deep tips using only attached cards. Scalp locks must
    # not bridge otherwise separate components on opposite sides of the neck.
    return flood(attached & deep, attached, downward=False)


def head_layout(cards, *, radius=0., smart=True, clean_shells=True, low_cut=.12,
                partition_cap=True):
    """Separate the upper shell from open locks, preserving partial grooms.

    Input cards are in metres relative to the head origin. Detection needs
    evidence of both a roof and surrounding hair. Winding is inferred from
    the upper shell and is never a reason to reject a single isolated card.
    """
    if not cards:
        raise ValueError("No cards to classify.")
    cloud = np.vstack([c.vertices for c in cards])
    top = float(np.percentile(cloud[:, 2], 99.5))
    r = radius or max(top / 1.36, 1e-5)
    normalized = cloud / r
    xy = np.linalg.norm(normalized[:, :2], axis=1)
    roof = (normalized[:, 2] > .73) & (xy < .72)
    shell = (normalized[:, 2] > .12) & (xy > .48) & (xy < 1.43)
    azimuth = np.arctan2(normalized[shell, 1], normalized[shell, 0])
    occupied = np.unique(np.floor((azimuth + np.pi) * (6 / np.pi)).astype(int) % 12)
    full = bool(roof.sum() >= 3 and len(occupied) >= 8)
    main, cap, regions, excluded, underlay = [], [], {}, {}, set()
    lower_back = set()
    min_frag, flat_z, flat_xy = .40, .25, .85
    if full and smart:
        # Adapt to short cuts without letting tiny debris set the length scale.
        lens = [c.length_m / r for c in cards if c.length_m >= .10 * r]
        med_len = float(np.median(lens)) if lens else 2.0
        if med_len < 1.15:
            min_frag = max(.18, min(.40, .35 * med_len))
            flat_z = max(.12, min(.25, .22 * med_len))
            flat_xy = max(.45, min(.85, .74 * med_len))
    # Signed radial facing is meaningful for a dome but ambiguous on a falling tail.
    high = [c.out_dot for c in cards if c.vertices[:, 2].max() > .65*r and abs(c.out_dot) > .25]
    sign = -1 if high and np.median(high) < 0 else 1
    for c in cards:
        p = c.vertices / r
        lo, hi = p.min(0), p.max(0)
        span = hi - lo
        face = sign * c.out_dot
        if full and smart:
            reason = None
            root = p[p[:, 2] >= hi[2] - .12 * span[2]].mean(0)
            # Some long inner curtains originate at the nape, below the
            # principal scalp. Preserve their coverage without giving them
            # the full area-based budget of a long exterior lock.
            # The root must be near the *exterior* of the neck. A panel
            # rooted inside the neck tends to re-emerge through a collar.
            # Winding alone cannot distinguish those from a real seam filler.
            backing = (hi[2] < low_cut and hi[2] > -.65 and span[2] > 1.25
                       and .80 < np.linalg.norm(root[:2]) < 1.25 and root[1] > .45
                       and hi[1] > 1.1)
            if backing:
                underlay.add(c.island_id)
            elif hi[2] < low_cut:
                # Long exterior layers share the normal back density budget.
                exterior_lower = (hi[2] > -1.05 and span[2] > 1.20
                                  and .70 < np.linalg.norm(root[:2]) < 1.45
                                  and root[1] > .25 and hi[1] > .65 and face > .25)
                if exterior_lower:
                    lower_back.add(c.island_id)
                    main.append(c)
                    regions[c.island_id] = BACK
                    continue
                reason = "low"
            elif c.length_m < min_frag * r or (span[2] < flat_z and max(span[:2]) < flat_xy):
                reason = "fragment"
            elif clean_shells and face < -.045:
                reason = "inward"
            if reason:
                excluded[c.island_id] = reason
                continue
        # Broad skull panels wrap over the head or across the temples.
        # Short, narrow forehead locks remain in the main pass.
        compact = lo[2] > -.76 and np.max(np.linalg.norm(p[:, :2], axis=1)) < 1.55
        wraps = ((span[1] > .90 and hi[1] > .28 and hi[2] > .55)
                 or (span[0] > 1.50 and lo[2] > .05))
        nape = lo[1] > .12 and hi[1] > .84 and face > .70
        if full and partition_cap and compact and ((wraps and face > .48) or nape):
            cap.append(c)
            continue
        tip = p[p[:, 2] <= lo[2] + .18 * span[2]].mean(0)
        if c.island_id in underlay:
            region = BACK
        elif tip[1] < -.34 and abs(tip[0]) < .85 and tip[2] > -.78:
            region = FRONT
        elif tip[1] < -.28 or (abs(tip[0]) > .60 and tip[1] < .12):
            region = SIDE
        else:
            region = BACK
        main.append(c)
        regions[c.island_id] = region
    if full and smart and main and "low" in excluded.values():
        hanging = _hanging_back_ids(cards, main, regions, excluded, r)
        for c in cards:
            if c.island_id in hanging:
                del excluded[c.island_id]
                main.append(c)
                regions[c.island_id] = BACK
                lower_back.add(c.island_id)
    if not main:
        # A cap alone or an unrecognised partial input can still be traced normally.
        main = list(cards)
        regions = {c.island_id: BACK for c in main}
        cap, excluded, full = [], {}, False
    return Layout(float(r), full, main, cap, regions, excluded, underlay, lower_back)


def allocate(total, weights, available):
    """Largest-remainder apportionment. Empty regions donate their budget."""
    w = np.asarray(weights, float)
    allowed = np.asarray(available, bool)
    if w.shape != allowed.shape or not np.isfinite(w).all() or np.any(w < 0):
        raise ValueError("Invalid region weights.")
    w = w * allowed
    if not np.any(w):
        raise ValueError("Give at least one available hair region a positive weight.")
    ideal = w * (total / w.sum())
    result = np.floor(ideal).astype(int)
    order = np.argsort(result - ideal, kind="stable")
    result[order[:total - result.sum()]] += 1
    return result


def accent_masks(cards, texture, threshold):
    """Measure chromaticity outliers, ignoring brightness and very dark texels."""
    if texture is None or not cards or not all(c.uvs is not None for c in cards):
        return {}
    if isinstance(texture, dict):
        if not texture:
            return {}
        fallback = texture.get(-1, next(iter(texture.values())))
        rgb = np.vstack([bilinear_sample_image(texture.get(c.material_index, fallback),
                                               c.uvs[c.faces].mean(1)) for c in cards])
    else:
        rgb = bilinear_sample_image(texture, np.vstack([c.uvs[c.faces].mean(1) for c in cards]))
    brightness = rgb.sum(1)
    valid = brightness > .045
    if not valid.any():
        return {}
    chroma = rgb / np.maximum(brightness[:, None], 1e-6)
    distance = np.linalg.norm(chroma - np.median(chroma[valid], axis=0), axis=1)
    mid = np.median(distance[valid])
    mad = np.median(np.abs(distance[valid] - mid))
    match = valid & (distance > max(threshold, mid + 5 * mad))
    if not match.any() or match.sum() > .25 * valid.sum():
        return {}
    result = {}
    start = 0
    for c in cards:
        end = start + len(c.faces)
        if match[start:end].any():
            result[c.island_id] = match[start:end]
        start = end
    return result


def trace_regions(layout, texture, *, count, steps, seed, min_length, weights,
                  threshold=.13, axis="AUTO", reverse=False, smart=True, root_filter=None):
    """Draw open paths within regions, retaining the same source indices and UVs."""
    main = layout.main
    options = dict(steps=steps, min_length=min_length, axis=axis, reverse=reverse, root_filter=root_filter)
    if weights is None:
        trace = trace_isolines(main, np.zeros(3), count=count, seed=seed, **options)
        trace["regions"] = np.array([layout.regions[i] for i in trace["card_ids"]], np.int32)
        return trace
    masks = accent_masks(main, texture, threshold)
    groups = [[c for c in main if layout.regions[c.island_id] == i] for i in range(3)]
    groups.append([c for c in main if c.island_id in masks])
    available = [bool(g) for g in groups]
    chunks = []
    skipped = []
    while True:
        budget = allocate(count, weights, available)
        chunks.clear()
        for i, n in enumerate(budget):
            if not n:
                continue
            group = groups[i]
            # Area alone lets the longest panels dominate. A partial length
            # correction allocates more paths to narrower secondary locks.
            face_weights = np.concatenate([
                masks[c.island_id].astype(float) if i == ACCENT else
                np.full(len(c.faces), 1 / max(.001, c.length_m)**.6)
                for c in group])
            # Use a separate, bounded draw for nape panels so a large
            # underlay cannot displace the principal rear locks.
            if i == BACK and layout.underlay:
                upper = [c for c in group if c.island_id not in layout.underlay]
                lower = [c for c in group if c.island_id in layout.underlay]
                reserve = min(int(n * .24), int(n * len(lower) / (len(lower) + 2)))
                if upper and reserve:
                    try:
                        backing = trace_isolines(
                            lower, np.zeros(3), count=reserve, seed=seed+17,
                            guard_radius=layout.radius, root_floor=-np.inf, **options)
                    except NoOpenPaths:
                        pass
                    else:
                        backing["regions"] = np.full(reserve, BACK, np.int32)
                        chunks.append(backing)
                        n -= reserve
                    use = np.repeat([c.island_id not in layout.underlay for c in group],
                                    [len(c.faces) for c in group])
                    face_weights = face_weights[use]
                    group = upper
            root_floor = -.65 if i == BACK and layout.underlay else -.05
            if i == BACK and layout.lower_back:
                for c in group:
                    if c.island_id in layout.lower_back:
                        root_floor = min(root_floor, c.vertices[:, 2].max() / layout.radius - .10)
            try:
                part = trace_isolines(group, np.zeros(3), count=int(n), seed=seed + 101*i,
                                       face_weights=face_weights,
                                       guard_radius=layout.radius if smart and layout.full_head else 0.,
                                       root_floor=root_floor,
                                       **options)
            except NoOpenPaths:
                available[i] = False
                if not any(available):
                    raise
                skipped.append(REGIONS[i])
                break
            part["regions"] = np.full(n, i, np.int32)
            chunks.append(part)
        else:
            break
    result = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0] if k != "axes"}
    result["axes"] = {key: sum(c["axes"].get(key, 0) for c in chunks)
                      for key in sorted(set().union(*(c["axes"] for c in chunks)))}
    result["skipped"] = skipped
    return result
