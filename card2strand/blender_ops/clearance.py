"""Bind-time head and garment envelopes. No runtime Python or normal-sign test."""
import numpy as np
from mathutils.bvhtree import BVHTree

from ..core.geometry import _barycentric_weights_batch, compute_angle_weighted_normals
from ..core.guides import clear_surface, detour, drape_surface, restore_length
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

    def surface_normals(self, points) -> np.ndarray:
        """Nearest face normals, using angle-weighted pseudonormals at seams."""
        if self.face_nrm is None:
            self.face_nrm, self.vert_nrm = compute_angle_weighted_normals(self.vertices, self.triangles)
        query = points.reshape(-1, 3)
        result = np.zeros(query.shape, np.float32)
        find = self.tree.find_nearest
        for start in range(0, len(query), 16384):
            chunk = query[start:start+16384]
            closest = np.empty(chunk.shape, float)
            faces = np.full(len(chunk), -1, np.int32)
            for i, pt in enumerate(chunk.tolist()):
                hit = find(pt)
                if hit is not None and hit[2] is not None:
                    closest[i], faces[i] = hit[0], hit[2]
            rows = np.flatnonzero(faces >= 0)
            ids = faces[rows]
            tri = self.triangles[ids]
            a, b, c = self.vertices[tri].astype(float).transpose(1, 0, 2)
            weights = np.column_stack(_barycentric_weights_batch(closest[rows], a, b, c))
            normals = self.face_nrm[ids]
            edge = weights.min(1) <= 1.e-4
            smooth = (weights[edge, :, None]*self.vert_nrm[tri[edge]]).sum(1)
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
        flags = np.zeros(len(paths), bool)
        for start in range(0, len(paths), 4096):
            chunk = paths[start:start+4096]
            a, b = chunk[:, :-1], chunk[:, 1:]
            possible = ((np.minimum(a, b) <= self.hi) & (np.maximum(a, b) >= self.lo)).all(2)
            i, j = np.nonzero(possible)
            delta = b[i, j] - a[i, j]
            lengths = np.linalg.norm(delta, axis=1)
            directions = delta / np.maximum(lengths[:, None], 1.e-12) if epsilon else delta
            for row, origin, vector, length in zip(i+start, a[i, j].tolist(), directions.tolist(), lengths.tolist()):
                if flags[row] or length <= epsilon:
                    continue
                hit = self.tree.ray_cast(origin, vector, length)[3]
                if hit is not None and (not epsilon or epsilon < hit < length-epsilon):
                    flags[row] = True
        return flags

    def grazing(self, paths, radii=None, margin=0.0, epsilon=0.0) -> np.ndarray:
        """Flag centreline crossings and radius overlaps at knots or midpoints."""
        flags = self.crossings(paths, epsilon=epsilon)
        if radii is None:
            return flags

        for start in range(0, len(paths), 4096):
            rows = np.flatnonzero(~flags[start:start+4096]) + start
            if not len(rows):
                continue
            for samples, dist in _radius_samples(paths[rows], radii[rows], margin):
                pad = dist[..., None]
                possible = ((samples >= self.lo - pad) & (samples <= self.hi + pad)).all(2)
                possible &= ~flags[rows, None] & (dist >= 0.)
                i, j = np.nonzero(possible)
                for row, pt, limit in zip(rows[i], samples[i, j].tolist(), dist[i, j].tolist()):
                    if not flags[row] and self.tree.find_nearest(pt, limit)[3] is not None:
                        flags[row] = True
        return flags

    def nearest_escape(self, points, radii, margin=0.0) -> np.ndarray:
        """Return [K, 3] unit directions away from each curve's deepest overlap.

        A crossing can fall between radius samples, so use the least clear
        sample even then. At exact contact use the triangle normal.
        """
        directions = np.zeros((len(points), 3), dtype=np.float64)
        if not len(points):
            return directions
        worst = np.full(len(points), -np.inf)
        for samples, limits in _radius_samples(points, radii, margin):
            for row, (curve, thresholds) in enumerate(zip(samples, limits)):
                for pt, limit in zip(curve, thresholds):
                    location, normal, _, distance = self.tree.find_nearest(pt)
                    if distance is None or limit - distance <= worst[row]:
                        continue
                    worst[row] = limit - distance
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
        counts = ((roots | shafts).sum(), shafts.sum(), caps.sum())
        if braid is not None:
            counts += (envelope.crossings(braid, 1.e-7).sum(),)
        results[obj.name] = counts
    if not results:
        raise ValueError("Choose a head collider or a collection of body and clothing meshes.")
    return results


def intersection_report(settings, positions, main, braid=None):
    counts = intersection_counts(settings, positions, main, braid)
    return " | ".join(f"{name} " + " / ".join(map(str, row)) for name, row in counts.items())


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
                                          side, gap, radius, strength=shoulder_drape)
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
    if clothing:
        # Keep a lock on the same side along its entire length. Exclude the
        # headdress by height, even when it shares a mesh with a costume.
        low = points[..., 2].min(1) < height
        front = points[:, -max(2, points.shape[1]//5):, 1].mean(1) < 0
        for mask, sign in ((front, -1), (~front, 1)):
            solve(low & mask, clothing, sign, height)
    return result
