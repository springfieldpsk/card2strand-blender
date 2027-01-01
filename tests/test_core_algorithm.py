"""Pure-Python / NumPy unit tests for Card2Strand core algorithms (no Blender required)."""
from __future__ import annotations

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
    TriangleMeshQuery,
    bilinear_sample_image,
    classify_hair_islands,
    compute_smooth_curl_noise,
    connected_components_from_faces,
    extract_card_guide,
    generate_strands_from_card_meshes,
    sample_halton_disk,
    srgb_to_linear,
)


def _make_strip_card(
    x_center: float,
    y_front: float,
    z_top: float,
    length: float,
    width: float,
    *,
    rotate_uv_90: bool = False,
    flip_winding: bool = False,
    nx: int = 4,
    ny: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create a subdivided hanging hair card strip facing -Y (front)."""
    xs = np.linspace(x_center - width * 0.5, x_center + width * 0.5, nx)
    zs = np.linspace(z_top, z_top - length, ny)
    verts = []
    uvs = []
    for j, z in enumerate(zs):
        t = j / max(ny - 1, 1)
        # Gentle outward curve along -Y
        y = y_front - 0.012 * np.sin(np.pi * t)
        for i, x in enumerate(xs):
            u = i / max(nx - 1, 1)
            verts.append([x, y, z])
            if rotate_uv_90:
                uvs.append([t, u])
            else:
                uvs.append([u, 1.0 - t])

    faces = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            a = j * nx + i
            b = a + 1
            c = a + nx
            d = c + 1
            if flip_winding:
                faces.append([a, b, c])
                faces.append([b, d, c])
            else:
                faces.append([a, c, b])
                faces.append([b, c, d])
    return (
        np.asarray(verts, dtype=np.float32),
        np.asarray(faces, dtype=np.int32),
        np.asarray(uvs, dtype=np.float32),
    )


def _make_double_shell_card(
    x_center: float,
    y_outer: float,
    thickness: float,
    z_top: float,
    length: float,
    width: float,
    *,
    rotate_uv_90: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create a stitched front+back double-shell sculpted lock (two UV islands sharing border verts)."""
    v_out, f_out, uv_out = _make_strip_card(
        x_center, y_outer, z_top, length, width, rotate_uv_90=rotate_uv_90, flip_winding=False
    )
    v_in, f_in, uv_in = _make_strip_card(
        x_center, y_outer + thickness, z_top, length, width, rotate_uv_90=rotate_uv_90, flip_winding=True
    )
    # Stitch outer border vertices of inner shell onto outer shell border so seam_shared_verts >= 8
    nx, ny = 4, 10
    for j in range(ny):
        for i in range(nx):
            if i == 0 or i == nx - 1 or j == 0 or j == ny - 1:
                idx = j * nx + i
                v_in[idx] = v_out[idx]
    # Shift inner UVs into a separate UV island
    uv_in = uv_in + np.array([0.0, 2.0], dtype=np.float32)

    verts = np.vstack([v_out, v_in])
    faces = np.vstack([f_out, f_in + len(v_out)])
    uvs = np.vstack([uv_out, uv_in])
    return verts, faces, uvs


def _make_uv_sphere(
    center: np.ndarray, radius: float, n_lat: int = 10, n_lon: int = 16
) -> tuple[np.ndarray, np.ndarray]:
    verts = []
    for i in range(n_lat + 1):
        phi = np.pi * i / n_lat
        for j in range(n_lon):
            theta = 2.0 * np.pi * j / n_lon
            x = center[0] + radius * np.sin(phi) * np.cos(theta)
            y = center[1] + radius * np.sin(phi) * np.sin(theta)
            z = center[2] + radius * np.cos(phi)
            verts.append([x, y, z])
    faces = []
    for i in range(n_lat):
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            a = i * n_lon + j
            b = i * n_lon + jn
            c = (i + 1) * n_lon + j
            d = (i + 1) * n_lon + jn
            if i > 0:
                faces.append([a, c, b])
            if i < n_lat - 1:
                faces.append([b, c, d])
    return np.asarray(verts, dtype=np.float32), np.asarray(faces, dtype=np.int32)


class TestCard2StrandCore(unittest.TestCase):
    def test_halton_disk_unit_bounds(self) -> None:
        rng = np.random.default_rng(42)
        pts = sample_halton_disk(256, rng, offset=1)
        self.assertEqual(pts.shape, (256, 2))
        r = np.linalg.norm(pts, axis=1)
        self.assertLessEqual(float(r.max()), 1.0 + 1e-6)
        self.assertGreater(float(np.std(pts[:, 0])), 0.35)
        self.assertGreater(float(np.std(pts[:, 1])), 0.35)

    def test_curl_noise_deterministic(self) -> None:
        pts = np.linspace(-0.2, 0.2, 60, dtype=np.float32).reshape(20, 3)
        n1 = compute_smooth_curl_noise(pts, seed=7)
        n2 = compute_smooth_curl_noise(pts, seed=7)
        np.testing.assert_allclose(n1, n2, atol=1e-7)

    def test_connected_components_and_double_shell_classification(self) -> None:
        head_center = np.array([0.0, 0.0, 1.30], dtype=np.float64)
        v1, f1, uv1 = _make_double_shell_card(
            x_center=-0.04, y_outer=-0.10, thickness=0.010,
            z_top=1.38, length=0.22, width=0.04, rotate_uv_90=False,
        )
        v2, f2, uv2 = _make_double_shell_card(
            x_center=0.04, y_outer=-0.10, thickness=0.012,
            z_top=1.38, length=0.20, width=0.04, rotate_uv_90=True,
        )
        verts = np.vstack([v1, v2])
        faces = np.vstack([f1, f2 + len(v1)])
        uvs = np.vstack([uv1, uv2])

        n_comp, _ = connected_components_from_faces(len(verts), faces)
        self.assertEqual(n_comp, 4)

        cards, report = classify_hair_islands(
            verts, faces, uvs, None, None, head_center, deduplicate_inner_shells=True
        )
        self.assertEqual(report["total_islands"], 4)
        self.assertEqual(report["seam_clusters"], 2)
        self.assertEqual(report["outer_cards"], 2)
        self.assertEqual(report["inner_shells_skipped"], 2)
        self.assertEqual(report["paired_thickness_count"], 2)
        # Measured interior thickness should closely match the ~10-12 mm sculpted thickness
        self.assertIsNotNone(report["median_thickness_mm"])
        self.assertGreater(report["median_thickness_mm"], 6.0)
        self.assertLess(report["median_thickness_mm"], 15.0)
        self.assertEqual(len(cards), 2)

    def test_uv_axis_detection_and_fallback(self) -> None:
        head_center = np.array([0.0, 0.0, 1.30], dtype=np.float64)
        scalp_v, _ = _make_uv_sphere(np.array([0.0, 0.0, 1.35]), 0.085)
        scalp_idx = PointCloudIndex(scalp_v)

        v_v, f_v, uv_v = _make_strip_card(0.0, -0.10, 1.38, 0.25, 0.04, rotate_uv_90=False)
        g_v = extract_card_guide(CardMesh("v_card", v_v, f_v, uv_v), scalp_idx, head_center, 16)
        self.assertEqual(g_v["param_mode"], "uv_v")
        self.assertLess(float(g_v["centerline"][-1, 2] - g_v["centerline"][0, 2]), -0.15)

        v_u, f_u, uv_u = _make_strip_card(0.0, -0.10, 1.38, 0.25, 0.04, rotate_uv_90=True)
        g_u = extract_card_guide(CardMesh("u_card", v_u, f_u, uv_u), scalp_idx, head_center, 16)
        self.assertEqual(g_u["param_mode"], "uv_u_rotated")
        self.assertLess(float(g_u["centerline"][-1, 2] - g_u["centerline"][0, 2]), -0.15)

        g_fb = extract_card_guide(
            CardMesh("fb_card", v_u, f_u, uv_u), scalp_idx, head_center, 16, ignore_uv=True
        )
        self.assertEqual(g_fb["param_mode"], "scalp_distance_fallback")
        self.assertLess(float(g_fb["centerline"][-1, 2] - g_fb["centerline"][0, 2]), -0.15)

    def test_full_generation_snapping_clearance_and_uv_colors(self) -> None:
        head_center = np.array([0.0, 0.0, 1.30], dtype=np.float64)
        collider = _make_uv_sphere(head_center, 0.085, n_lat=10, n_lon=14)
        scalp = _make_uv_sphere(np.array([0.0, 0.0, 1.33]), 0.086, n_lat=8, n_lon=12)

        v1, f1, uv1 = _make_strip_card(-0.03, -0.092, 1.37, 0.22, 0.045, rotate_uv_90=False)
        v2, f2, uv2 = _make_strip_card(0.03, -0.092, 1.37, 0.22, 0.045, rotate_uv_90=True)
        cards = [
            CardMesh("left", v1, f1, uv1, island_id=0, sculpted_thickness_m=0.010),
            CardMesh("right", v2, f2, uv2, island_id=1, sculpted_thickness_m=0.010),
        ]

        # Synthetic horizontal red-to-blue gradient texture [H=16, W=16, 3]
        tex = np.zeros((16, 16, 3), dtype=np.float32)
        xs = np.linspace(0.0, 1.0, 16, dtype=np.float32)
        tex[:, :, 0] = xs[None, :]
        tex[:, :, 2] = 1.0 - xs[None, :]

        cfg = GenerationConfig(
            n_strands=400,
            points_per_strand=12,
            seed=42,
            snap_roots_to_scalp=True,
            max_root_snap_mm=50.0,
            collider_clearance_mm=2.5,
            sample_uv_colors=True,
        )
        res = generate_strands_from_card_meshes(
            cards,
            head_center=head_center,
            config=cfg,
            scalp_mesh=scalp,
            collider_mesh=collider,
            texture_linear_rgb=tex,
            texture_origin_bottom_left=True,
        )

        self.assertEqual(res["positions"].shape, (400, 12, 3))
        self.assertEqual(res["strand_radii"].shape, (400, 12))
        self.assertEqual(res["strand_uvs"].shape, (400, 12, 2))
        self.assertEqual(res["strand_colors"].shape, (400, 12, 3))

        st = res["stats"]
        self.assertEqual(st["param_mode_counts"], {"uv_v": 1, "uv_u_rotated": 1})
        self.assertTrue(st["sampled_uv_colors"])
        self.assertGreater(st["snapped_roots"], 0)
        self.assertLess(st["root_snap_after_max_mm"], 0.05)

        # Verify sampled colors span gradient range (not constant)
        self.assertGreater(float(res["strand_colors"][:, :, 0].std()), 0.10)

        # Verify collider clearance on non-root points
        q = TriangleMeshQuery(collider[0], collider[1])
        _, sd, _, _ = q.nearest_surface(res["positions"][:, 1:, :].reshape(-1, 3))
        self.assertGreaterEqual(float(sd.min()), 0.0020)

    def test_bilinear_and_srgb(self) -> None:
        img = np.zeros((4, 4, 3), dtype=np.float32)
        img[0, 0] = [1.0, 0.0, 0.0]  # bottom-left (u=0, v=0)
        img[3, 3] = [0.0, 0.0, 1.0]  # top-right (u=1, v=1)
        uvs = np.array([[0.0, 0.0], [0.9999, 0.9999]], dtype=np.float32)
        out = bilinear_sample_image(img, uvs, origin_bottom_left=True)
        np.testing.assert_allclose(out[0], [1.0, 0.0, 0.0], atol=1e-4)
        np.testing.assert_allclose(out[1], [0.0, 0.0, 1.0], atol=1e-3)

        lin = srgb_to_linear(np.array([0.0, 0.5, 1.0], dtype=np.float32))
        self.assertAlmostEqual(float(lin[0]), 0.0, places=6)
        self.assertAlmostEqual(float(lin[1]), 0.214041, places=4)
        self.assertAlmostEqual(float(lin[2]), 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
