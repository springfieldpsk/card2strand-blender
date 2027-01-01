"""Connected transverse isolines with fixed-topology triangle anchors.

Trace both ways from an area-sampled triangle. Consecutive intersections
always share a vertex. This lets us resample by arc length *inside* each
triangle, including on cards with fewer rows than requested hair points.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

if TYPE_CHECKING:
    from .islands import CardMesh


class _TraceMesh(NamedTuple):
    vertices: np.ndarray
    card_lo: np.ndarray
    card_hi: np.ndarray
    card_span: np.ndarray
    field: np.ndarray
    uv: np.ndarray | None
    source: np.ndarray
    island_ids: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    probability: np.ndarray
    faces: list[list[int]]
    values: list[float]
    stride: int
    across: dict[int, tuple[int, int]]
    axes: dict[str, int]


class NoOpenPaths(ValueError):
    """No usable paths in a region. Its density can be redistributed."""


def _field(card: CardMesh, axis: str) -> tuple[np.ndarray, str]:
    if card.flow is not None:
        return card.flow, "Attribute"
    if card.uvs is None:
        raise ValueError("Next Gen needs a UV map or a Float flow attribute. Use Classic for UV-less hair.")
    if axis == "AUTO":
        # The least correlated UV coordinate is transverse, even for rotated strips.
        centered = card.vertices.astype(float) - card.vertices.mean(0)
        principal = np.linalg.eigh(centered.T @ centered)[1][:, -1]
        uv = card.uvs.astype(float) - card.uvs.mean(0)
        corr = np.abs((centered @ principal) @ uv) / np.maximum(np.linalg.norm(uv, axis=0), 1e-12)
        index = int(np.argmin(corr))
    else:
        index = ("U", "V").index(axis)
    return card.uvs[:, index], "UV"[index]


def _manifold_edges(faces: list[list[int]], stride: int) -> dict[int, tuple[int, int]]:
    """Map each two-sided edge to its opposite vertices in face order."""
    adjacent = defaultdict(list)
    for a, b, c in faces:
        for i, j, k in ((a, b, c), (b, c, a), (c, a, b)):
            key = i * stride + j if i < j else j * stride + i
            adjacent[key].append(k)
    return {key: (v[0], v[1]) for key, v in adjacent.items() if len(v) == 2}


def _trace(
    face: list[int],
    h: float,
    values: list[float],
    across: dict[int, tuple[int, int]],
    stride: int,
) -> list[tuple[int, int]] | None:
    """Cross only manifold edges, ordering each intersection low to high."""
    a, b, c = face
    for _ in range(3):
        if values[a] < h <= values[b]:
            break
        a, b, c = b, c, a
    else:
        return None

    def walk(i: int, j: int, k: int) -> list[tuple[int, int]] | None:
        half = []
        across_get = across.get
        for _ in range(1024):
            if values[k] < h:
                previous, i = i, k
            else:
                previous, j = j, k
            if i == a and j == b:
                return None  # closed loop
            half.append((i, j))
            key = i * stride + j if i < j else j * stride + i
            neighbours = across_get(key)
            if neighbours is None:
                return half
            k = neighbours[0] if neighbours[1] == previous else neighbours[1]
        return None

    first = walk(a, b, c)
    if first is None:
        return None
    other = across.get(a * stride + b if a < b else b * stride + a)
    second = walk(a, b, other[0] if other[1] == c else other[1]) if other is not None else []
    if second is None:
        return None
    return first[::-1] + [(a, b)] + second


def _resample(
    paths: list[list[tuple[int, int]]],
    heights: list[float],
    field: np.ndarray,
    vertices: np.ndarray,
    center: np.ndarray,
    steps: int,
    min_length: float,
    reverse: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    sizes = np.array([len(p) for p in paths])
    ends = sizes.cumsum() - 1
    starts = ends + 1 - sizes
    lo, hi = np.concatenate(paths).T
    t = (np.repeat(heights, sizes) - field[lo]) / (field[hi] - field[lo])
    xyz = vertices[lo] + t[:, None] * (vertices[hi] - vertices[lo])
    # A positive gap between rows makes a single searchsorted safe for all paths.
    dist = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    dist[ends[:-1]] = 1.0
    arc = np.r_[0., dist.cumsum()]
    length = arc[ends] - arc[starts]
    start, end = xyz[starts], xyz[ends]
    drop = start[:, 2] - end[:, 2]
    lo_pt = np.where(drop[:, None] > 0, end, start)
    hi_pt = np.where(drop[:, None] > 0, start, end)
    lo_vec = lo_pt - center
    lo_r = np.linalg.norm(lo_vec, axis=1)
    hi_r = np.linalg.norm(hi_pt - center, axis=1)
    chord_vec = hi_pt - lo_pt
    chord = np.linalg.norm(chord_vec, axis=1)
    # Only reverse gravity for an outward spike rooted high on the scalp.
    cos_out = (chord_vec * lo_vec).sum(1) / np.maximum(chord * lo_r, 1.e-12)
    upward_spike = ((np.abs(drop) > .004) & (lo_pt[:, 2] > center[2] + .30 * lo_r)
                    & (hi_r > lo_r + .20 * chord) & (cos_out > .60))
    # At the back of the head a ponytail tie also points radially outward.
    # Keep gravity there unless the lower end is above the rear slope.
    upward_spike &= lo_vec[:, 2] > lo_vec[:, 1]
    nearer_end = np.where(drop > 0, hi_r > lo_r, lo_r > hi_r)
    flip = np.where((np.abs(drop) > .004) & ~upward_spike, drop < 0, nearer_end)
    if reverse:
        flip = ~flip
    lin = np.linspace(0., 1., steps)
    query = arc[starts, None] + length[:, None] * np.where(flip[:, None], 1 - lin, lin)
    i = np.searchsorted(arc, query, side="right") - 1
    i = np.clip(i, starts[:, None], ends[:, None] - 1)
    f = np.clip((query - arc[i]) / np.maximum(arc[i + 1] - arc[i], 1e-12), 0., 1.)
    points = xyz[i] + f[..., None] * (xyz[i + 1] - xyz[i])
    segments = np.diff(points, axis=1)
    spacing = np.linalg.norm(segments, axis=2)
    dirs = segments / np.maximum(spacing[..., None], 1e-12)
    min_dot = (dirs[:, 1:] * dirs[:, :-1]).sum(2).min(1)
    # A ringlet can have a short chord, but must still be smooth and open.
    open_shape = ((chord > .30 * length)
                  | ((chord > .14 * length) & (length >= 3. * min_length) & (min_dot > .72)))
    valid = (length >= min_length) & open_shape & (spacing.min(1) > .00004) & (min_dot > .12)
    i, f = i[valid], f[valid]
    # A is the shared corner. The two Blender Mix nodes evaluate
    # mix(mix(A, B, edge_t), C, face_t), equivalent to barycentric weights.
    common_low = lo[i] == lo[i + 1]
    a = np.where(common_low, lo[i], hi[i])
    b = np.where(common_low, hi[i], lo[i])
    c = np.where(common_low, hi[i + 1], lo[i + 1])
    wb = (1 - f) * np.where(common_low, t[i], 1 - t[i])
    wc = f * np.where(common_low, t[i + 1], 1 - t[i + 1])
    edge_t = np.clip(wb / np.maximum(1 - wc, 1e-12), 0., 1.)
    return valid, points[valid], a, b, c, edge_t, wc


def _prepare_trace_mesh(
    cards: Sequence[CardMesh],
    axis: str,
    face_weights: np.ndarray | None,
) -> _TraceMesh:
    """Concatenate traceable card arrays, sampling probabilities and edge adjacency."""
    fields, faces, points, indices, uvs, islands, sampling = [], [], [], [], [], [], []
    bounds = []
    axes: Counter[str] = Counter()
    offset = 0
    face_offset = 0
    for card in cards:
        start = face_offset
        face_offset += len(card.faces)
        field, mode = _field(card, axis)
        if not np.isfinite(field).all():
            continue
        lo, hi = float(np.min(field)), float(np.max(field))
        if hi - lo < 1e-8:
            continue
        bounds.append((lo, hi))
        axes[mode] += 1
        if face_weights is not None:
            sampling.append(face_weights[start:face_offset])
        fields.append(field)
        points.append(card.vertices)
        faces.append(card.faces + offset)
        indices.append(
            card.source_indices if card.source_indices is not None else np.arange(len(field)) + offset
        )
        if card.uvs is not None:
            uvs.append(card.uvs)
        islands.extend([card.island_id] * len(card.faces))
        offset += len(field)
    if not faces:
        raise NoOpenPaths("No varying transverse coordinates. Check UV axis or the flow attribute.")
    vertices = np.vstack(points).astype(float)
    card_lo, card_hi = np.repeat(bounds, [len(f) for f in faces], axis=0).T
    card_span = card_hi - card_lo
    triangles = np.vstack(faces)
    field = np.concatenate(fields).astype(float)
    uv = np.vstack(uvs) if len(uvs) == len(points) else None
    source = np.concatenate(indices).astype(np.int32)
    island_ids = np.array(islands, np.int32)
    p, q, r = vertices[triangles].transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(q - p, r - p), axis=1)
    if sampling:
        area *= np.concatenate(sampling)
    lower = field[triangles].min(1)
    upper = field[triangles].max(1)
    area[upper - lower < 1e-9] = 0.
    if not np.isfinite(area).all() or area.sum() <= 0.:
        raise NoOpenPaths("No traceable triangles. Check the card geometry and UV map.")
    probability = area / area.sum()
    face_list = triangles.tolist()
    values = field.tolist()
    stride = len(vertices)
    across = _manifold_edges(face_list, stride)
    return _TraceMesh(
        vertices=vertices,
        card_lo=card_lo,
        card_hi=card_hi,
        card_span=card_span,
        field=field,
        uv=uv,
        source=source,
        island_ids=island_ids,
        lower=lower,
        upper=upper,
        probability=probability,
        faces=face_list,
        values=values,
        stride=stride,
        across=across,
        axes=dict(axes),
    )


def _sample_trace_levels(
    rng: np.random.Generator,
    chosen: np.ndarray,
    mesh: _TraceMesh,
) -> np.ndarray:
    """Draw stratified isoline heights while preserving exact RNG draw order."""
    size = len(chosen)
    raw = rng.uniform(mesh.lower[chosen], mesh.upper[chosen])
    # Only strips narrower than one atlas interval need a local grid.
    narrow = mesh.card_span[chosen] < .0625
    peaks = np.where(narrow, 4., 16.)
    span = np.where(narrow, mesh.card_span[chosen], 1.)
    base = np.where(narrow, mesh.card_lo[chosen], 0.)
    u = (raw - base) / np.maximum(span, 1e-9)
    peak_u = np.rint(u * peaks) / peaks
    h_u = np.where(rng.random(size) < .64, peak_u + rng.normal(0., .14 / peaks, size), u)
    h = base + h_u * span
    pad = np.minimum(1e-6, .25 * (mesh.upper[chosen] - mesh.lower[chosen]))
    # A peak may lie beyond a narrow UV sliver. Do not pile all those
    # samples onto one vertex or edge of the atlas.
    h = np.where((h <= mesh.lower[chosen]) | (h >= mesh.upper[chosen]), raw, h)
    return np.clip(h, mesh.lower[chosen] + pad, mesh.upper[chosen] - pad)


def _filter_trace_batch(
    valid: np.ndarray,
    pos: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    s: np.ndarray,
    t: np.ndarray,
    guard_radius: float,
    root_floor: float,
    root_filter: Callable[[np.ndarray], np.ndarray] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Apply optional guard-radius and root-predicate filters to a resampled batch."""
    if guard_radius and len(pos):
        # Reject paths clipped at a UV side edge, and transverse traces
        # starting far down the shaft. Preserve the full range of bangs.
        delta = pos[:, 0] - pos[:, -1]
        keep = ((np.linalg.norm(delta, axis=1) >= .38 * guard_radius)
                & (pos[:, :, 2].max(1) >= root_floor * guard_radius))
        valid[valid] = keep
        pos, a, b, c, s, t = (value[keep] for value in (pos, a, b, c, s, t))
    if root_filter is not None and len(pos):
        keep = root_filter(pos)
        valid[valid] = keep
        pos, a, b, c, s, t = (value[keep] for value in (pos, a, b, c, s, t))
    return valid, pos, a, b, c, s, t


def _append_trace_chunk(
    chunks: dict[str, list[np.ndarray]],
    mesh: _TraceMesh,
    origins: list[int],
    valid: np.ndarray,
    pos: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    s: np.ndarray,
    t: np.ndarray,
) -> None:
    """Append one accepted batch of traced strands and interpolated attributes."""
    chunks["card_ids"].append(mesh.island_ids[np.asarray(origins)[valid]])
    chunks["positions"].append(pos.astype(np.float32))
    for name, idx in (("edge_a", a), ("edge_b", b), ("face_c", c)):
        chunks[name].append(mesh.source[idx])
    chunks["edge_t"].append(s.astype(np.float32))
    chunks["face_t"].append(t.astype(np.float32))
    if mesh.uv is not None:
        edge = mesh.uv[a] + s[..., None] * (mesh.uv[b] - mesh.uv[a])
        chunks["strand_uvs"].append((edge + t[..., None] * (mesh.uv[c] - edge)).astype(np.float32))


def trace_isolines(
    cards: Sequence[CardMesh],
    center: np.ndarray,
    *,
    count: int,
    steps: int,
    seed: int,
    min_length: float,
    axis: str = "AUTO",
    reverse: bool = False,
    face_weights: np.ndarray | None = None,
    guard_radius: float = 0.,
    root_floor: float = -.05,
    root_filter: Callable[[np.ndarray], np.ndarray] | None = None,
) -> dict[str, Any]:
    """Return exact evaluated vertex indices, UVs and point positions in metres."""
    if count < 1 or steps < 6 or not cards:
        raise ValueError("Next Gen requires hair cards and at least 6 points per strand.")
    rng = np.random.default_rng(seed)
    mesh = _prepare_trace_mesh(cards, axis, face_weights)

    chunks: dict[str, list[np.ndarray]] = defaultdict(list)
    found = attempts = 0
    budget = max(1024, 10 * count)
    while found < count and attempts < budget:
        size = min(2048, max(128, count - found), budget - attempts)
        chosen = rng.choice(len(mesh.faces), size, p=mesh.probability)
        attempts += size
        h = _sample_trace_levels(rng, chosen, mesh)
        paths, heights, origins = [], [], []
        for face_id, level in zip(chosen.tolist(), h.tolist()):
            path = _trace(mesh.faces[face_id], level, mesh.values, mesh.across, mesh.stride)
            if path:
                paths.append(path)
                heights.append(level)
                origins.append(face_id)
        if not paths:
            if not found and attempts >= 4096:
                break
            continue
        valid, pos, a, b, c, s, t = _resample(
            paths, heights, mesh.field, mesh.vertices, center, steps, min_length, reverse)
        valid, pos, a, b, c, s, t = _filter_trace_batch(
            valid, pos, a, b, c, s, t, guard_radius, root_floor, root_filter)
        if not len(pos):
            if not found and attempts >= 4096:
                break
            continue
        _append_trace_chunk(chunks, mesh, origins, valid, pos, a, b, c, s, t)
        found += len(pos)

    if found < count:
        raise NoOpenPaths(f"Traced {found}/{count} open strands. Check flow direction, lower Min Lock "
                         "Length or switch to Classic for closed/irregular cards.")
    result: dict[str, Any] = {name: np.concatenate(parts)[:count] for name, parts in chunks.items()}
    result["axes"] = dict(mesh.axes)
    return result
