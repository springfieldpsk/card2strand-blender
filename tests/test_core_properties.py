"""Fast, zero-Blender property-based and randomized oracle tests for Card2Strand core."""
from __future__ import annotations

from collections import deque
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from card2strand.core import (
    CardMesh,
    GenerationConfig,
    PointCloudIndex,
    StrandVolume,
    TriangleMeshQuery,
    classify_hair_islands,
    compute_angle_weighted_normals,
    connected_components_from_faces,
    generate_strands_from_card_meshes,
    project_volume,
    sample_halton_disk,
    volume_offsets,
)
from card2strand.core.generator import _halton_1d
from card2strand.core.pigment import calibrate
from card2strand.core.regions import _near_vertices


def _bfs_components_oracle(n_verts: int, faces: np.ndarray) -> tuple[int, np.ndarray]:
    """Independent BFS vertex equivalence-class reference oracle."""
    adj: list[list[int]] = [[] for _ in range(n_verts)]
    for row in np.asarray(faces, dtype=np.int32).reshape(-1, 3):
        a, b, c = int(row[0]), int(row[1]), int(row[2])
        for u, v in ((a, b), (b, c), (c, a)):
            if u != v:
                adj[u].append(v)
                adj[v].append(u)

    labels = np.full(n_verts, -1, dtype=np.int32)
    comp_id = 0
    for start in range(n_verts):
        if labels[start] != -1:
            continue
        q = deque([start])
        labels[start] = comp_id
        while q:
            u = q.popleft()
            for v in adj[u]:
                if labels[v] == -1:
                    labels[v] = comp_id
                    q.append(v)
        comp_id += 1
    return comp_id, labels


def _canonicalize_partition(labels: np.ndarray) -> np.ndarray:
    """Relabel equivalence classes by first-seen order for exact comparison."""
    mapping: dict[int, int] = {}
    out = np.empty_like(labels)
    next_id = 0
    for i, val in enumerate(labels.tolist()):
        if val not in mapping:
            mapping[val] = next_id
            next_id += 1
        out[i] = mapping[val]
    return out


def _scalar_radical_inverse(index: int, base: int) -> float:
    """Independent scalar radical-inverse oracle."""
    denom = 1.0
    result = 0.0
    n = index
    while n > 0:
        n, digit = divmod(n, base)
        denom *= base
        result += digit / denom
    return result


def _point_to_segment_closest(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom <= 1e-24:
        return a.copy()
    t = float(np.clip(np.dot(p - a, ab) / denom, 0.0, 1.0))
    return a + t * ab


def _point_to_triangle_oracle(
    p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray
) -> tuple[np.ndarray, float]:
    """Independent closest-point-on-triangle oracle (plane projection + 3 edges)."""
    ab = b - a
    ac = c - a
    normal = np.cross(ab, ac)
    n2 = float(np.dot(normal, normal))

    candidates: list[np.ndarray] = [
        _point_to_segment_closest(p, a, b),
        _point_to_segment_closest(p, b, c),
        _point_to_segment_closest(p, c, a),
    ]
    if n2 > 1e-24:
        # Project p onto triangle plane and check barycentric coordinates
        dist_plane = float(np.dot(p - a, normal)) / n2
        proj = p - dist_plane * normal
        v0 = ab
        v1 = ac
        v2 = proj - a
        d00 = float(np.dot(v0, v0))
        d01 = float(np.dot(v0, v1))
        d11 = float(np.dot(v1, v1))
        d20 = float(np.dot(v2, v0))
        d21 = float(np.dot(v2, v1))
        denom = d00 * d11 - d01 * d01
        if abs(denom) > 1e-24:
            v = (d11 * d20 - d01 * d21) / denom
            w = (d00 * d21 - d01 * d20) / denom
            u = 1.0 - v - w
            if u >= -1e-12 and v >= -1e-12 and w >= -1e-12:
                candidates.append(proj)

    best_cp = candidates[0]
    best_d2 = float(np.dot(p - best_cp, p - best_cp))
    for cp in candidates[1:]:
        d2 = float(np.dot(p - cp, p - cp))
        if d2 < best_d2:
            best_d2 = d2
            best_cp = cp
    return best_cp, float(np.sqrt(max(best_d2, 0.0)))


def _make_random_hair_card(
    rng: np.random.Generator,
    card_id: int,
    *,
    scale: float = 1.0,
    mirror_x: bool = False,
    with_uv: bool = True,
    add_degenerate: bool = False,
) -> CardMesh:
    """Create a randomized hanging card mesh with optional UV removal and degenerate tris."""
    nx = int(rng.integers(3, 6))
    ny = int(rng.integers(5, 10))
    width = float(rng.uniform(0.025, 0.06)) * scale
    length = float(rng.uniform(0.10, 0.28)) * scale
    x_center = float(rng.uniform(-0.08, 0.08)) * scale
    if mirror_x:
        x_center = -x_center
    y_front = float(rng.uniform(-0.12, -0.07)) * scale
    z_top = float(rng.uniform(1.30, 1.42)) * scale

    xs = np.linspace(x_center - width * 0.5, x_center + width * 0.5, nx)
    zs = np.linspace(z_top, z_top - length, ny)
    verts = []
    uvs = []
    rotate_uv = bool(rng.integers(0, 2))
    jitter_amp = width * 0.04
    for j, z in enumerate(zs):
        t = j / max(ny - 1, 1)
        y = y_front - 0.015 * scale * np.sin(np.pi * t)
        for i, x in enumerate(xs):
            u = i / max(nx - 1, 1)
            px = x + float(rng.uniform(-jitter_amp, jitter_amp))
            if mirror_x:
                px = -px
            verts.append([px, y, z])
            uvs.append([t, u] if rotate_uv else [u, 1.0 - t])

    faces = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            a = j * nx + i
            b = a + 1
            c = a + nx
            d = c + 1
            faces.append([a, c, b])
            faces.append([b, c, d])

    if add_degenerate and len(verts) >= 3:
        # Mix in zero-area and tiny sliver triangles referencing existing/coincident verts
        base_idx = len(verts)
        verts.append(list(verts[0]))
        verts.append([verts[0][0] + 1e-10 * scale, verts[0][1], verts[0][2]])
        uvs.append([0.0, 0.0])
        uvs.append([0.0, 0.0])
        faces.append([0, 0, 0])
        faces.append([0, base_idx, base_idx + 1])

    v_arr = np.asarray(verts, dtype=np.float32)
    f_arr = np.asarray(faces, dtype=np.int32)
    uv_arr = np.asarray(uvs, dtype=np.float32) if with_uv else None
    return CardMesh(
        name=f"fuzz_card_{card_id}",
        vertices=v_arr,
        faces=f_arr,
        uvs=uv_arr,
        island_id=card_id,
    )


class TestConnectedComponentsOracle(unittest.TestCase):
    def test_30_randomized_meshes_exact_partition(self) -> None:
        rng = np.random.default_rng(1001)
        cases: list[tuple[str, int, np.ndarray]] = [
            ("empty", 0, np.empty((0, 3), dtype=np.int32)),
            ("isolated_only", 7, np.empty((0, 3), dtype=np.int32)),
            ("single_tri", 3, np.array([[0, 1, 2]], dtype=np.int32)),
            ("degenerate_self_tri", 4, np.array([[1, 1, 1], [2, 2, 3]], dtype=np.int32)),
            (
                "chain_and_isolated",
                12,
                np.array([[i, i + 1, i + 2] for i in range(0, 8, 2)], dtype=np.int32),
            ),
            (
                "high_degree_hub",
                25,
                np.array([[0, i, (i % 24) + 1] for i in range(1, 25)], dtype=np.int32),
            ),
            (
                "duplicate_tris",
                6,
                np.array([[0, 1, 2], [2, 1, 0], [0, 1, 2], [3, 4, 5], [3, 4, 5]], dtype=np.int32),
            ),
        ]

        # Add 23 randomized multi-cluster meshes to reach 30 total cases
        for idx in range(23):
            n_clusters = int(rng.integers(1, 7))
            verts_used = 0
            tri_rows: list[list[int]] = []
            for _ in range(n_clusters):
                c_size = int(rng.integers(1, 14))
                if c_size >= 3:
                    n_tris = int(rng.integers(1, c_size * 3))
                    for _ in range(n_tris):
                        a, b, c = rng.integers(verts_used, verts_used + c_size, size=3).tolist()
                        tri_rows.append([a, b, c])
                verts_used += c_size
            # Randomly sprinkle isolated tail vertices
            verts_used += int(rng.integers(0, 5))
            faces = (
                np.asarray(tri_rows, dtype=np.int32).reshape(-1, 3)
                if tri_rows
                else np.empty((0, 3), dtype=np.int32)
            )
            # Randomly permute vertex IDs so component indices are scrambled
            if verts_used > 0 and len(faces) > 0:
                perm = rng.permutation(verts_used).astype(np.int32)
                faces = perm[faces]
                rng.shuffle(faces)
            cases.append((f"rand_{idx}", verts_used, faces))

        self.assertEqual(len(cases), 30)
        for name, n_verts, faces in cases:
            with self.subTest(case=name, n_verts=n_verts, n_faces=len(faces)):
                exp_count, exp_labels = _bfs_components_oracle(n_verts, faces)
                got_count, got_labels = connected_components_from_faces(n_verts, faces)
                self.assertEqual(got_count, exp_count)
                self.assertEqual(got_labels.shape, (n_verts,))
                np.testing.assert_array_equal(
                    _canonicalize_partition(got_labels),
                    _canonicalize_partition(exp_labels),
                )


class TestHaltonAndDiskProperties(unittest.TestCase):
    def test_halton_1d_exact_float64_parity(self) -> None:
        for base in (2, 3, 5, 7):
            for offset in (1, 17, 997):
                for size in (0, 1, 7, 1024):
                    with self.subTest(base=base, offset=offset, size=size):
                        actual = _halton_1d(size, base, offset)
                        expected = np.asarray(
                            [_scalar_radical_inverse(offset + k, base) for k in range(size)],
                            dtype=np.float64,
                        )
                        self.assertEqual(actual.dtype, np.float64)
                        self.assertEqual(actual.shape, (size,))
                        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-15)
                        if size > 0:
                            self.assertTrue(np.all((actual >= 0.0) & (actual < 1.0)))

    def test_sample_halton_disk_bounds_determinism_and_quadrants(self) -> None:
        pts_a = sample_halton_disk(512, np.random.default_rng(77), offset=13)
        pts_b = sample_halton_disk(512, np.random.default_rng(77), offset=13)
        np.testing.assert_array_equal(pts_a, pts_b)
        self.assertEqual(pts_a.shape, (512, 2))
        self.assertTrue(np.isfinite(pts_a).all())
        r2 = np.sum(pts_a.astype(np.float64) ** 2, axis=1)
        self.assertLessEqual(float(r2.max()), 1.0 + 1e-6)

        # Well-distributed across all 4 quadrants
        q1 = int(np.sum((pts_a[:, 0] > 0) & (pts_a[:, 1] > 0)))
        q2 = int(np.sum((pts_a[:, 0] < 0) & (pts_a[:, 1] > 0)))
        q3 = int(np.sum((pts_a[:, 0] < 0) & (pts_a[:, 1] < 0)))
        q4 = int(np.sum((pts_a[:, 0] > 0) & (pts_a[:, 1] < 0)))
        for count in (q1, q2, q3, q4):
            self.assertGreater(count, 90)


class TestSpatialProximityAndMeshQueryOracle(unittest.TestCase):
    def test_point_cloud_index_15_randomized_clouds(self) -> None:
        rng = np.random.default_rng(2027)
        for idx in range(15):
            n_cloud = int(rng.integers(1, 61))
            n_query = 0 if idx == 0 else int(rng.integers(1, 81))
            scale = float(10.0 ** rng.uniform(-2.0, 2.0))
            cloud = rng.normal(0.0, scale, size=(n_cloud, 3))
            queries = rng.normal(0.0, scale * 1.5, size=(n_query, 3))
            index = PointCloudIndex(cloud)
            got_d, got_i = index.query_distances(queries)
            self.assertEqual(got_d.shape, (n_query,))
            self.assertEqual(got_i.shape, (n_query,))
            if n_query == 0:
                continue
            diff = queries[:, None, :] - cloud[None, :, :]
            brute_d = np.linalg.norm(diff, axis=2)
            exp_d = brute_d.min(axis=1)
            np.testing.assert_allclose(got_d, exp_d, rtol=0.0, atol=1e-12)
            # Distance to the returned index must equal the true minimum distance
            chosen_d = np.linalg.norm(queries - cloud[got_i], axis=1)
            np.testing.assert_allclose(chosen_d, exp_d, rtol=0.0, atol=1e-12)

    def test_triangle_mesh_query_15_randomized_meshes_and_barycentric_uv(self) -> None:
        rng = np.random.default_rng(3031)
        for _idx in range(15):
            n_tris = int(rng.integers(1, 18))
            scale = float(10.0 ** rng.uniform(-2.0, 1.0))
            # Build random tilted, stretched, and small triangles
            verts_list: list[np.ndarray] = []
            faces_list: list[list[int]] = []
            uv_list: list[np.ndarray] = []
            for _ti in range(n_tris):
                center = rng.normal(0.0, 2.0 * scale, size=3)
                stretch = np.array(
                    [rng.uniform(0.02, 1.0), rng.uniform(0.02, 1.0), rng.uniform(0.02, 1.0)]
                ) * scale
                tri = center[None, :] + rng.normal(0.0, 1.0, size=(3, 3)) * stretch[None, :]
                base = len(verts_list)
                verts_list.extend(tri)
                faces_list.append([base, base + 1, base + 2])
                uv_list.extend(rng.uniform(0.0, 1.0, size=(3, 2)))

            verts = np.asarray(verts_list, dtype=np.float64)
            faces = np.asarray(faces_list, dtype=np.int32)
            uvs = np.asarray(uv_list, dtype=np.float64)

            # Check angle-weighted normals on non-degenerate faces/vertices
            face_nrm, vert_nrm = compute_angle_weighted_normals(verts, faces)
            self.assertTrue(np.isfinite(face_nrm).all())
            self.assertTrue(np.isfinite(vert_nrm).all())
            tri_areas = 0.5 * np.linalg.norm(
                np.cross(verts[faces[:, 1]] - verts[faces[:, 0]], verts[faces[:, 2]] - verts[faces[:, 0]]),
                axis=1,
            )
            valid_faces = tri_areas > 1e-10 * scale * scale
            if valid_faces.any():
                np.testing.assert_allclose(
                    np.linalg.norm(face_nrm[valid_faces], axis=1), 1.0, rtol=0.0, atol=1e-10
                )
                used_verts = np.unique(faces[valid_faces])
                np.testing.assert_allclose(
                    np.linalg.norm(vert_nrm[used_verts], axis=1), 1.0, rtol=0.0, atol=1e-10
                )

            query = TriangleMeshQuery(verts, faces)
            n_q = int(rng.integers(5, 25))
            queries = rng.normal(0.0, 2.5 * scale, size=(n_q, 3))
            # Include queries near triangle interiors, edges, and vertices
            for k in range(min(3, n_q)):
                tri = verts[faces[k % n_tris]]
                if k == 0:
                    queries[k] = tri.mean(axis=0) + face_nrm[k % n_tris] * (0.05 * scale)
                elif k == 1:
                    queries[k] = 0.5 * (tri[0] + tri[1]) + rng.normal(0.0, 0.05 * scale, size=3)
                else:
                    queries[k] = tri[0] + rng.normal(0.0, 0.05 * scale, size=3)

            got_cp, got_sd, got_nrm, _ = query.nearest_surface(queries)
            self.assertTrue(np.isfinite(got_cp).all())
            self.assertTrue(np.isfinite(got_sd).all())
            self.assertTrue(np.isfinite(got_nrm).all())
            if valid_faces.all():
                np.testing.assert_allclose(np.linalg.norm(got_nrm, axis=1), 1.0, rtol=0.0, atol=1e-9)

            for qi, qpt in enumerate(queries):
                best_d = np.inf
                for fi in range(n_tris):
                    a, b, c = verts[faces[fi]]
                    _, d = _point_to_triangle_oracle(qpt, a, b, c)
                    if d < best_d:
                        best_d = d
                self.assertAlmostEqual(abs(float(got_sd[qi])), best_d, delta=1e-10)
                self.assertAlmostEqual(float(np.linalg.norm(qpt - got_cp[qi])), best_d, delta=1e-10)

            # Exact barycentric UV reproduction for random interior points on a single-triangle query
            for ti in range(min(3, n_tris)):
                if not valid_faces[ti]:
                    continue
                tri_v = verts[faces[ti]]
                tri_uv = uvs[faces[ti]]
                single_q = TriangleMeshQuery(tri_v, np.array([[0, 1, 2]], dtype=np.int32))
                raw_w = rng.uniform(0.1, 1.0, size=(8, 3))
                raw_w /= raw_w.sum(axis=1, keepdims=True)
                pts = raw_w @ tri_v
                exp_uv = (raw_w @ tri_uv).astype(np.float32)
                got_uv = single_q.sample_barycentric_uvs(pts, tri_uv)
                np.testing.assert_allclose(got_uv, exp_uv, rtol=0.0, atol=1e-5)


class TestNearVerticesOracle(unittest.TestCase):
    def test_40_randomized_pairs_exact_match(self) -> None:
        rng = np.random.default_rng(4049)

        def brute_near(a: np.ndarray, b: np.ndarray, dist: float) -> bool:
            if len(a) == 0 or len(b) == 0:
                return False
            d = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
            return bool((d < dist).any())

        cases: list[tuple[str, np.ndarray, np.ndarray, float]] = [
            ("empty_a", np.empty((0, 3)), np.array([[0.0, 0.0, 0.0]]), 1.0),
            ("single_hit", np.array([[0.0, 0.0, 0.0]]), np.array([[0.999, 0.0, 0.0]]), 1.0),
            ("single_miss", np.array([[0.0, 0.0, 0.0]]), np.array([[1.001, 0.0, 0.0]]), 1.0),
            ("grazing_exact", np.array([[0.0, 0.0, 0.0]]), np.array([[0.5, 0.0, 0.0]]), 0.5),
            ("grazing_just_inside", np.array([[0.0, 0.0, 0.0]]), np.array([[0.5 - 1e-9, 0.0, 0.0]]), 0.5),
            ("disjoint_far", rng.normal(-10.0, 1.0, (40, 3)), rng.normal(10.0, 1.0, (40, 3)), 1.0),
            ("overlapping", rng.normal(0.0, 1.0, (50, 3)), rng.normal(0.0, 1.0, (50, 3)), 0.3),
            ("dense_300_hit", rng.normal(0.0, 2.0, (300, 3)), rng.normal(0.0, 2.0, (300, 3)), 0.5),
            ("dense_300_miss", rng.normal(-5.0, 0.5, (300, 3)), rng.normal(5.0, 0.5, (300, 3)), 0.2),
        ]

        # Fill remaining 31 randomized cases to total 40
        for idx in range(31):
            na = int(rng.integers(1, 70))
            nb = int(rng.integers(1, 70))
            sep = float(rng.choice([0.0, 0.5, 1.5, 4.0]))
            dist = float(rng.uniform(0.05, 1.8))
            a = rng.normal(0.0, 1.0, size=(na, 3))
            b = rng.normal(sep, 1.0, size=(nb, 3))
            cases.append((f"rand_{idx}", a, b, dist))

        self.assertEqual(len(cases), 40)
        for name, a, b, dist in cases:
            with self.subTest(case=name):
                expected = brute_near(a, b, dist)
                actual = _near_vertices(a, b, dist)
                self.assertEqual(bool(actual), expected)


class TestEndToEndFuzzAndInvariants(unittest.TestCase):
    def test_fuzz_cards_scales_mirror_uvless_degenerate_and_determinism(self) -> None:
        scenarios = [
            (0.01, False, True, False, 11),
            (1.0, False, True, True, 23),
            (1.0, True, False, True, 37),
            (50.0, False, True, True, 53),
            (50.0, True, False, False, 71),
        ]
        for scale, mirror_x, with_uv, add_degen, seed in scenarios:
            with self.subTest(
                scale=scale, mirror_x=mirror_x, with_uv=with_uv, add_degen=add_degen, seed=seed
            ):
                rng = np.random.default_rng(seed)
                n_cards = 3
                cards = [
                    _make_random_hair_card(
                        rng,
                        cid,
                        scale=scale,
                        mirror_x=mirror_x,
                        with_uv=with_uv,
                        add_degenerate=add_degen,
                    )
                    for cid in range(n_cards)
                ]
                hc = np.array([0.0, 0.0, 1.30 * scale], dtype=np.float64)

                # Verify classify_hair_islands never crashes on combined card mesh
                verts = np.vstack([c.vertices for c in cards])
                offset = 0
                face_parts = []
                uv_parts = []
                for c in cards:
                    face_parts.append(c.faces + offset)
                    offset += len(c.vertices)
                    if with_uv and c.uvs is not None:
                        uv_parts.append(c.uvs)
                faces = np.vstack(face_parts)
                uvs = np.vstack(uv_parts) if uv_parts else None
                classified, report = classify_hair_islands(
                    verts,
                    faces,
                    uvs,
                    None,
                    None,
                    hc,
                    min_tris=4,
                    min_length_m=0.02 * scale,
                    seam_weld_mm=0.2 * scale,
                )
                self.assertEqual(report["total_islands"], n_cards)
                self.assertGreaterEqual(len(classified), 1)

                cfg = GenerationConfig(
                    n_strands=48,
                    points_per_strand=10,
                    seed=seed,
                    ignore_uv=not with_uv,
                    snap_roots_to_scalp=False,
                    collider_clearance_mm=0.0,
                    sample_uv_colors=with_uv,
                )
                res1 = generate_strands_from_card_meshes(cards, head_center=hc, config=cfg)
                res2 = generate_strands_from_card_meshes(cards, head_center=hc, config=cfg)

                self.assertEqual(res1["positions"].shape, (48, 10, 3))
                self.assertEqual(res1["strand_radii"].shape, (48, 10))
                self.assertTrue(np.isfinite(res1["positions"]).all())
                self.assertTrue(np.isfinite(res1["strand_radii"]).all())
                self.assertTrue(np.all(res1["strand_radii"] > 0.0))

                # Bit-for-bit determinism for equal seed
                np.testing.assert_array_equal(res1["positions"], res2["positions"])
                np.testing.assert_array_equal(res1["strand_radii"], res2["strand_radii"])
                np.testing.assert_array_equal(res1["card_ids"], res2["card_ids"])
                if res1["strand_uvs"] is not None:
                    self.assertTrue(np.isfinite(res1["strand_uvs"]).all())
                    np.testing.assert_array_equal(res1["strand_uvs"], res2["strand_uvs"])

    def test_pigment_calibrate_invariants(self) -> None:
        rng = np.random.default_rng(5051)
        for label, rgb in [
            ("ldr_unit", rng.uniform(0.0, 1.0, size=(12, 8, 3)).astype(np.float32)),
            ("hdr_bright", rng.uniform(0.0, 4.5, size=(12, 8, 3)).astype(np.float32)),
            ("zeros", np.zeros((6, 4, 3), dtype=np.float32)),
        ]:
            with self.subTest(case=label):
                # Neutral identity (strength=0.0, ev=0.0, saturation=1.0)
                ident, pig0 = calibrate(rgb, strength=0.0, ev=0.0, saturation=1.0)
                np.testing.assert_array_equal(ident, rgb)
                self.assertEqual(pig0, 0.0)

                # Active calibration: finite, non-negative, bounded
                out, pig = calibrate(rgb, strength=1.0, ev=0.25, saturation=1.15)
                self.assertEqual(out.shape, rgb.shape)
                self.assertTrue(np.isfinite(out).all())
                self.assertTrue(np.all(out >= 0.0))
                self.assertTrue(np.isfinite(pig))
                self.assertGreaterEqual(pig, 0.0)

    def test_strand_volume_and_project_volume_invariants(self) -> None:
        rng = np.random.default_rng(6067)
        n_strands, n_pts = 36, 12
        t = np.linspace(0.0, 1.0, n_pts)
        base_x = rng.uniform(-0.08, 0.08, size=(n_strands, 1))
        base_y = rng.uniform(-0.10, 0.10, size=(n_strands, 1))
        pts = np.stack(
            [
                np.broadcast_to(base_x, (n_strands, n_pts)),
                base_y - 0.02 * np.sin(np.pi * t)[None, :],
                np.broadcast_to(1.35 - 0.25 * t[None, :], (n_strands, n_pts)),
            ],
            axis=-1,
        )
        max_shift_mm = 18.0
        spec = StrandVolume(bundle_size=12, seed=99, max_shift_mm=max_shift_mm, head_radius=0.105)
        locks = volume_offsets(pts, spec)

        self.assertEqual(locks.offset.shape, pts.shape)
        self.assertTrue(np.isfinite(locks.offset).all())
        self.assertTrue(np.isfinite(locks.width).all())
        self.assertTrue(np.isfinite(locks.tone).all())
        # Root anchors must remain strictly zero
        np.testing.assert_array_equal(locks.offset[:, 0], 0.0)
        # Offset magnitudes must be bounded by max_shift_mm (in metres)
        norms = np.linalg.norm(locks.offset, axis=2)
        self.assertLessEqual(float(norms.max()), max_shift_mm * 1e-3 + 1e-12)

        # project_volume invariants with an orthonormal frame
        normal = np.broadcast_to(np.array([0.0, -1.0, 0.0]), pts.shape).copy()
        tangent = np.broadcast_to(np.array([0.0, 0.0, -1.0]), pts.shape).copy()
        side = np.cross(normal, tangent)
        max_m = max_shift_mm * 1e-3
        proj = project_volume(locks.offset, normal, side, tangent, max_m)
        self.assertEqual(proj.shape, pts.shape)
        self.assertTrue(np.isfinite(proj).all())
        np.testing.assert_array_equal(proj[:, 0], 0.0)
        proj_bound = np.hypot(np.abs(proj[:, :, 0]) + np.abs(proj[:, :, 2]), proj[:, :, 1]).max()
        self.assertLessEqual(float(proj_bound), max_m + 1e-12)


if __name__ == "__main__":
    unittest.main()
