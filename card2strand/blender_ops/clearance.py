"""Bind-time head and garment envelopes. No runtime Python."""
from __future__ import annotations

from typing import Any

from mathutils.bvhtree import BVHTree
import numpy as np

from ..core.geometry import _barycentric_weights_batch, compute_angle_weighted_normals
from ..core.guides import clear_surface, detour, drape_surface, limit_bends, restore_length
from .mesh_extract import extract_simple_mesh_world


def _radius_samples(paths, radii, margin):
    """Yield knots and segment midpoints with their local clearance thresholds."""
    yield paths, radii + margin
    yield (.5 * (paths[:, :-1] + paths[:, 1:]),
           .5 * (radii[:, :-1] + radii[:, 1:]) + margin)


class Envelope:
    """First depth from the outside, even on an open or double-sided panel."""

    def __init__(self, meshes):
        vertices, triangles = [], []
        start = 0
        for v, f in meshes:
            vertices.append(v)
            triangles.append(f+start)
            start += len(v)
        v = np.concatenate(vertices)
        tris = np.concatenate(triangles)
        self.vertices, self.triangles = v, tris
        self.face_nrm = self.vert_nrm = None
        self.lo, self.hi = v.min(0), v.max(0)
        self.tree = BVHTree.FromPolygons(v.tolist(), tris.tolist(), all_triangles=True)
        self._occupied = None

    def _near_surface(self, points):
        """Conservative broad phase for many short segments inside a large AABB.

        Mark triangle boxes plus one cell of padding using a difference array.
        An empty cell rules out contact anywhere within one pitch of the query.
        """
        if self._occupied is None:
            self._pitch = max(float((self.hi-self.lo).max()) / 128, 1.e-6)
            shape = np.floor((self.hi-self.lo) / self._pitch).astype(int) + 1
            grid = np.zeros(shape+1, np.int32)
            cells = np.floor((self.vertices-self.lo) / self._pitch).astype(int)[self.triangles]
            lo = np.maximum(cells.min(1)-1, 0)
            hi = np.minimum(cells.max(1)+2, shape)
            for corner in range(8):
                idx = tuple((hi if corner & (1 << i) else lo)[:, i] for i in range(3))
                np.add.at(grid, idx, (-1)**corner.bit_count())
            for axis in range(3):
                grid.cumsum(axis=axis, out=grid)
            self._occupied = grid[:-1, :-1, :-1] > 0
        cell = np.floor((points-self.lo) / self._pitch).astype(np.int32)
        np.clip(cell, 0, np.array(self._occupied.shape)-1, out=cell)
        return self._occupied[tuple(np.moveaxis(cell, -1, 0))]

    def surface_normals(self, points, mask=None, *, nearest=None) -> np.ndarray:
        """Angle-weighted normals at seams. Optionally save queried hit positions."""
        if mask is not None and not mask.all():
            # Continue the nearest active normal along each strand, never
            # across adjacent strands. Unqueried strands keep zero normals.
            result = np.zeros(points.shape, np.float32)
            if not mask.any():
                return result
            selected = points[mask]
            hits = selected.copy() if nearest is not None else None
            result[mask] = self.surface_normals(selected, nearest=hits)
            if nearest is not None:
                nearest[mask] = hits
            j = np.arange(points.shape[1])
            left = np.maximum.accumulate(np.where(mask, j, -len(j)), axis=1)
            right = np.minimum.accumulate(np.where(mask, j, 2*len(j))[:, ::-1], axis=1)[:, ::-1]
            index = np.where(j-left <= right-j, left, right).clip(0, len(j)-1)
            return result[np.arange(len(points))[:, None], index]
        face_nrm, vert_nrm = self.face_nrm, self.vert_nrm
        if face_nrm is None or vert_nrm is None:
            face_nrm, vert_nrm = compute_angle_weighted_normals(self.vertices, self.triangles)
            self.face_nrm, self.vert_nrm = face_nrm, vert_nrm
        query = points.reshape(-1, 3)
        result = np.zeros(query.shape, np.float32)
        find = self.tree.find_nearest
        for start in range(0, len(query), 16384):
            chunk = query[start:start+16384]
            hits = [(i, hit[2], tuple(hit[0])) for i, pt in enumerate(chunk.tolist())
                    if (hit := find(pt)) is not None and hit[2] is not None]
            if not hits:
                continue
            rows, ids, closest = map(np.asarray, zip(*hits))
            if nearest is not None:
                nearest.reshape(-1, 3)[start+rows] = closest
            tri = self.triangles[ids]
            a, b, c = self.vertices[tri].astype(float).transpose(1, 0, 2)
            weights = np.column_stack(_barycentric_weights_batch(closest, a, b, c))
            normals = face_nrm[ids]
            edge = weights.min(1) <= 1.e-4
            smooth = (weights[edge, :, None]*vert_nrm[tri[edge]]).sum(1)
            length = np.linalg.norm(smooth, axis=1, keepdims=True)
            normals[edge] = np.where(length > 1.e-12, smooth/np.maximum(length, 1.e-12), normals[edge])
            result[start+rows] = normals
        return result.reshape(points.shape)

    def open_roots(self, paths, skull_radius=0.):
        # Reject intersections before committing the triangle anchors.
        end = min(4, paths.shape[1])
        keep = ~self.crossings(paths[:, :end])
        if skull_radius:
            # Discard short inward-facing stubs buried inside a full head.
            dist = np.linalg.norm(paths, axis=2) / skull_radius
            keep &= ~((dist.max(1) < .98) & (dist[:, -1] < .80) &
                      (dist[:, 0] > dist[:, -1]) &
                      (np.linalg.norm(paths[:, -1]-paths[:, 0], axis=1) < .75*skull_radius))
        return keep

    def crossings(self, paths, epsilon=0.):
        """One flag per strand. Chunk the broad phase for large grooms."""
        return self.grazing(paths, epsilon=epsilon)

    def _mark_crossings(self, chunk, active, flags, epsilon):
        paths = chunk if len(active) == len(chunk) else chunk[active]
        a, b = paths[:, :-1], paths[:, 1:]
        possible = ((np.minimum(a, b) <= self.hi) & (np.maximum(a, b) >= self.lo)).all(2)
        i, j = np.nonzero(possible)
        origins = a[i, j]
        delta = b[i, j] - origins
        if len(i) > 4096:
            near = self._near_surface(origins + .5*delta)
            near |= (np.abs(delta) > 2*self._pitch).any(1)
            i, origins, delta = i[near], origins[near], delta[near]
        lengths = np.linalg.norm(delta, axis=1)
        directions = delta / np.maximum(lengths[:, None], 1.e-12) if epsilon else delta
        for row, origin, vector, length in zip(
            active[i], origins.tolist(), directions.tolist(), lengths.tolist()
        ):
            if flags[row] or length <= epsilon:
                continue
            hit = self.tree.ray_cast(origin, vector, length)[3]
            if hit is not None and (not epsilon or epsilon < hit < length-epsilon):
                flags[row] = True

    def grazing(self, paths, radii=None, margin=0.0, epsilon=0.0) -> np.ndarray:
        """Flag centreline crossings and radius overlaps at knots or midpoints."""
        flags = np.zeros(len(paths), bool)
        if not len(paths) or paths.shape[1] == 0:
            return flags

        for start in range(0, len(paths), 4096):
            chunk = paths[start:start+4096]
            hits = flags[start:start+4096]
            # Contiguous knot slices let NumPy reduce across all strands at once.
            knots = np.ascontiguousarray(chunk.swapaxes(0, 1))
            # A non-finite knot must not hide valid segments elsewhere on a strand.
            s_lo, s_hi = np.fmin.reduce(knots, axis=0), np.fmax.reduce(knots, axis=0)
            active = np.flatnonzero(((s_lo <= self.hi) & (s_hi >= self.lo)).all(1))
            if len(active):
                self._mark_crossings(chunk, active, hits, epsilon)
            if radii is None:
                continue

            # Midpoint radii cannot exceed the largest knot radius on a strand.
            pad = np.fmax.reduce(radii[start:start+4096], axis=1, keepdims=True) + margin
            nearby = ((s_lo <= self.hi + pad) & (s_hi >= self.lo - pad)).all(1)
            rows = np.flatnonzero(nearby & ~hits) + start
            if not len(rows):
                continue
            for samples, dist in _radius_samples(paths[rows], radii[rows], margin):
                pad = dist[..., None]
                possible = ((samples >= self.lo - pad) & (samples <= self.hi + pad)).all(2)
                possible &= ~flags[rows, None] & (dist >= 0.)
                i, j = np.nonzero(possible)
                if len(i) > 4096:
                    near = self._near_surface(samples[i, j]) | (dist[i, j] > self._pitch)
                    i, j = i[near], j[near]
                for row, pt, limit in zip(rows[i], samples[i, j].tolist(), dist[i, j].tolist()):
                    if not flags[row] and self.tree.find_nearest(pt, limit)[3] is not None:
                        flags[row] = True
        return flags

    def nearest_escape(self, points, radii, margin=0.0) -> np.ndarray:
        """Return [K, 3] unit directions away from each curve's deepest overlap.

        Only query samples that can touch the collider. At exact contact
        use the triangle normal.
        """
        directions = np.zeros((len(points), 3), dtype=np.float64)
        if not len(points) or not points.shape[1]:
            return directions
        worst = np.full(len(points), -np.inf)
        find = self.tree.find_nearest
        for samples, limits in _radius_samples(points, radii, margin):
            pad = limits[..., None]
            i, j = np.nonzero(((samples >= self.lo-pad) & (samples <= self.hi+pad)).all(2))
            for row, pt, limit in zip(i.tolist(), samples[i, j].tolist(), limits[i, j].tolist()):
                location, normal, _, distance = find(pt)
                if distance is None or limit - distance <= worst[row]:
                    continue
                worst[row] = limit - distance
                directions[row] = np.subtract(pt, location) if distance > 0. else normal
        # A segment can cross a thin panel between all sampled locations.
        mid = points.shape[1] // 2
        for row in np.flatnonzero(worst == -np.inf):
            pt = .5 * (points[row, mid] + points[row, (points.shape[1]-1)//2])
            location, normal, _, distance = find(pt)
            if distance is not None:
                directions[row] = pt - location if distance > 0. else normal
        lengths = np.linalg.norm(directions, axis=1, keepdims=True)
        np.divide(directions, lengths, out=directions, where=lengths > 0.)
        return directions

    def sample(self, points, sign, radius, ceiling=np.inf):
        xz = points[..., ::2].reshape(-1, 2)
        lo = np.maximum(xz.min(0), self.lo[::2])
        hi = np.minimum(xz.max(0), self.hi[::2])
        hi[1] = min(hi[1], ceiling)
        if np.any(hi < lo):
            return None
        if np.isfinite(ceiling):
            lo[0] = max(self.lo[0], lo[0] - radius)
            hi[0] = min(self.hi[0], hi[0] + radius)
        pitch = max(radius/72, (hi-lo).max()/650, 1.e-6)
        lo -= pitch*3
        nx, nz = np.ceil((hi-lo)/pitch).astype(int)+4
        start = float(self.hi[1]+pitch if sign == 1 else self.lo[1]-pitch)
        direction = (0., -sign, 0.)
        xs = (lo[0]+np.arange(nx)*pitch).tolist()
        zs = (lo[1]+np.arange(nz)*pitch).tolist()
        raw = np.full((nx+2, nz+2), -np.inf, np.float32)
        depth = np.full((nx, nz), -np.inf, np.float32)
        cast = np.zeros((nx, nz), bool)
        ready = np.zeros_like(cast)

        def fill(occupied):
            # Every requested centre needs exactly its clipped 3x3 footprint.
            # Cache misses too, so overlapping footprints never recast a ray.
            padded = np.pad(occupied, 1)
            ring = np.logical_or.reduce([padded[i:i+nx, j:j+nz] for i in range(3) for j in range(3)])
            ix, iz = np.nonzero(ring & ~cast)
            ray_cast = self.tree.ray_cast
            for i, j in zip(ix.tolist(), iz.tolist()):
                hit = ray_cast((xs[i], start, zs[j]), direction)[0]
                if hit is not None:
                    raw[i+1, j+1] = sign*hit.y
            cast[ix, iz] = True
            ix, iz = np.nonzero(occupied)
            depth[ix, iz] = np.maximum.reduce([raw[ix+i, iz+j] for i in range(3) for j in range(3)])
            ready[ix, iz] = True

        # Detour keeps Z fixed. Mark the union of horizontal search intervals
        # with a difference array, including strands starting outside the grid.
        ix, iz = np.rint((xz-lo)/pitch).astype(np.int32).T
        valid = (iz >= 0) & (iz < nz) & (xz[:, 1] <= ceiling)
        ix, iz = ix[valid], iz[valid]
        if np.isfinite(ceiling):
            pad = int(np.ceil(.72*radius/pitch))
            spans = np.zeros((nx+1, nz), np.int32)
            np.add.at(spans, ((ix-pad).clip(0, nx), iz), 1)
            np.add.at(spans, ((ix+pad+1).clip(0, nx), iz), -1)
            occupied = spans[:-1].cumsum(0) > 0
        else:
            occupied = np.zeros_like(ready)
            inside = (ix >= 0) & (ix < nx)
            occupied[ix[inside], iz[inside]] = True
        fill(occupied)

        def lookup(q):
            ix, iz = np.rint((q[..., ::2]-lo)/pitch).astype(np.int32).transpose(2, 0, 1)
            valid = (ix >= 0) & (ix < nx) & (iz >= 0) & (iz < nz) & (q[..., 2] <= ceiling)
            result = np.full(ix.shape, -np.inf, np.float32)
            x, z = ix[valid], iz[valid]
            # Quarter samples, length trimming and 3D draping can reach new
            # rows. Complete their footprints before returning any depth.
            missing = ~ready[x, z]
            if missing.any():
                extra = np.zeros_like(ready)
                extra[x[missing], z[missing]] = True
                fill(extra)
            result[valid] = depth[x, z]
            return result
        return lookup


def colliders(settings, source, center, rotation):
    def extract(objects):
        meshes = []
        for obj in objects:
            if obj == source:
                raise ValueError("Keep the source hair cards outside the collision collection.")
            mesh = extract_simple_mesh_world(obj)
            if mesh:
                v, f = mesh
                meshes.append(((v-center) @ rotation, f))
        if not meshes:
            raise ValueError("The collider selection contains no usable mesh faces.")
        return Envelope(meshes)

    face = extract([settings.collider_mesh]) if settings.collider_mesh else None
    group = settings.collision_collection
    clothing = extract([obj for obj in group.all_objects if obj != settings.collider_mesh]) if group else None
    return face, clothing


def intersection_counts(settings, positions, main, braid=None):
    """Evaluate every selected mesh separately, including any head accessories."""
    targets = [settings.collider_mesh] if settings.collider_mesh else []
    if settings.collision_collection:
        targets.extend(o for o in settings.collision_collection.all_objects
                       if o.type == 'MESH' and o != settings.collider_mesh)
    results = {}
    for obj in targets:
        mesh = extract_simple_mesh_world(obj)
        if not mesh:
            continue
        envelope = Envelope([mesh])
        roots = envelope.crossings(positions[:main, :4], 1.e-7)
        shafts = envelope.crossings(positions[:main, 3:], 1.e-7)
        caps = envelope.crossings(positions[main:], 1.e-7)
        counts: tuple[Any, ...] = ((roots | shafts).sum(), shafts.sum(), caps.sum())
        if braid is not None:
            counts += (envelope.crossings(braid, 1.e-7).sum(),)
        results[obj.name] = counts
    if not results:
        raise ValueError("Choose a head collider or a collection of body and clothing meshes.")
    return results


def intersection_report(settings, positions, main, braid=None):
    counts = intersection_counts(settings, positions, main, braid)
    return " | ".join(f"{name} " + " / ".join(map(str, row)) for name, row in counts.items())


def _face_contacts(face, q, clearance, radius, step, crossing):
    """Measure signed depth along an outward normal, even on a thin shell."""
    nearest = q.copy()
    normal = face.surface_normals(q, nearest=nearest)
    radial = q - [0., 0., .25*radius]
    radial /= np.maximum(np.linalg.norm(radial, axis=1, keepdims=True), 1.e-12)
    outward = (normal * radial).sum(1) > 0.
    direction = np.where(outward[:, None], normal, radial)
    needed = clearance - ((q-nearest)*direction).sum(1)

    # On the inner wall, the nearest point says nothing about the thickness
    # still to traverse. Measure the outer skin from outside the bounding box.
    back = np.flatnonzero(~outward)
    if len(back):
        reach = np.linalg.norm(face.hi-face.lo) + step
        origins = q[back] + reach*radial[back]
        cast = face.tree.ray_cast
        for row, origin, ray in zip(back, origins.tolist(), (-radial[back]).tolist()):
            distance = cast(origin, ray, reach)[3]
            if distance is not None:
                needed[row] = clearance[row] + reach - distance
            else:
                needed[row] = clearance[row] - np.linalg.norm(q[row]-nearest[row])

    # An off-centre hit may have a midpoint normal nearly parallel to the
    # segment. Slide both endpoints radially past it instead.
    if crossing is not None:
        missed = crossing & (needed < step)
        direction[missed] = radial[missed]
        needed[missed] = step
    return direction, needed


def _face_offset(face, paths, radii, radius, gap):
    """Spread the strongest local contact at each knot along its lock."""
    step = max(gap, .015*radius)
    delta = np.zeros_like(paths)
    depth = np.zeros(paths.shape[:2])
    for mid, (samples, limits) in enumerate(_radius_samples(paths, radii, gap)):
        pad = limits[..., None]
        near = ((samples >= face.lo-pad) & (samples <= face.hi+pad)).all(2)
        if mid:
            # A thin surface can fall between all three samples. Test the
            # complete segment and give both endpoints a minimum escape step.
            a, b = paths[:, :-1], paths[:, 1:]
            i, j = np.nonzero(((np.minimum(a, b) <= face.hi) &
                               (np.maximum(a, b) >= face.lo)).all(2))
            crossing = np.zeros_like(near)
            crossing[i, j] = face.crossings(np.stack((a[i, j], b[i, j]), axis=1))
            near |= crossing
        else:
            near[:, 0] = False
        i, j = np.nonzero(near)
        if not len(i):
            continue
        direction, needed = _face_contacts(face, samples[i, j], limits[i, j], radius, step,
                                           crossing[i, j] if mid else None)
        for k in (j, j+1) if mid else (j,):
            use = needed > depth[i, k]
            depth[i[use], k[use]] = needed[use]
            delta[i[use], k[use]] = needed[use, None]*direction[use]

    lock = np.clip(np.arange(paths.shape[1])/3., 0., 1.)
    delta[:, 0] = 0.
    for _ in range(3):
        delta[:, 1:-1] = .25*(delta[:, :-2] + 2*delta[:, 1:-1] + delta[:, 2:])
    return delta * lock[None, :, None]


def _clear_face(result, radii, radius, gap, face, idx):
    """Retry only unresolved strands, keeping the original arc and bind root."""
    original = result[idx]
    for _ in range(6):
        paths = result[idx]
        pushed = paths + _face_offset(face, paths, radii[idx], radius, gap)
        candidate = restore_length(original, pushed)
        if paths.shape[1] > 2:
            candidate = limit_bends(original, candidate)
        candidate[:, 0] = original[:, 0]
        result[idx] = candidate
        still = face.crossings(result[idx])
        if not still.any():
            break
        idx, original = idx[still], original[still]


def avoid(points, radii, radius, gap, face, clothing, height, *, shoulder_drape=0.):
    result = points.copy()

    def solve(mask, envelope, side, ceiling=np.inf):
        if not mask.any():
            return
        paths = result[mask]
        lookup = envelope.sample(paths, side, radius, ceiling)
        if lookup is not None:
            if np.isfinite(ceiling):
                steered = detour(paths, lookup, side, gap, radius, ceiling)
                if shoulder_drape > 0.:
                    clear = drape_surface(steered, radii[mask], lookup, envelope.surface_normals,
                                          side, gap, radius, strength=shoulder_drape, masked_normals=True)
                else:
                    clear = clear_surface(steered, radii[mask], lookup, side, gap, radius)
                paths = restore_length(paths, clear)
                # Trimming can move knots across the panel boundary. Recheck
                # interior samples on the new segments before storing offsets.
            result[mask] = clear_surface(paths, radii[mask], lookup, side, gap, radius)

    if face:
        # Only the facial side. Do not project the nape through the skull.
        front = (points[:, :, 1].mean(1) < -.25*radius) & (points[:, -1, 1] < 0.)
        solve(front, face, -1)
        residual = face.crossings(result)
        if residual.any():
            _clear_face(result, radii, radius, gap, face, np.flatnonzero(residual))
    if clothing:
        # Keep a lock on the same side along its entire length. Exclude the
        # headdress by height, even when it shares a mesh with a costume.
        low = points[..., 2].min(1) < height
        front = points[:, -max(2, points.shape[1]//5):, 1].mean(1) < 0
        for mask, sign in ((front, -1), (~front, 1)):
            solve(low & mask, clothing, sign, height)
    return result
