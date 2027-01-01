"""Targeted Blender-free coverage tests for color_sampling, spatial, and fringe_layers."""
from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from card2strand.core import spatial
from card2strand.core.color_sampling import (
    _trace_linked_image,
    bilinear_sample_image,
    extract_blender_image_linear_rgb,
    find_material_diffuse_image,
    find_material_diffuse_images,
    sample_card_textures,
    srgb_to_linear,
)
from card2strand.core.fringe_layers import FringeLayers, layer_fringe


class _MockPixels:
    """Minimal stand-in for Blender bpy_prop_array Image.pixels."""

    def __init__(self, data: np.ndarray) -> None:
        self._data = np.asarray(data, dtype=np.float32).ravel()

    def foreach_get(self, buf: np.ndarray) -> None:
        buf[:] = self._data


class _MockLink:
    def __init__(self, from_node: Any) -> None:
        self.from_node = from_node


class _MockSocket:
    def __init__(self, from_node: Any = None) -> None:
        self.links = [_MockLink(from_node)] if from_node is not None else []
        self.is_linked = from_node is not None


class _MockInputs(dict[str, _MockSocket]):
    """Minimal stand-in for Blender bpy_prop_collection Node.inputs."""

    def __iter__(self) -> Any:
        return iter(self.values())


class _MockNode:
    def __init__(
        self,
        node_type: str,
        *,
        image: Any = None,
        inputs: dict[str, _MockSocket] | None = None,
    ) -> None:
        self.type = node_type
        self.image = image
        self.inputs = _MockInputs(inputs or {})


class _MockNodeTree:
    def __init__(self, nodes: list[_MockNode]) -> None:
        self.nodes = nodes


class _MockMaterial:
    def __init__(self, node_tree: _MockNodeTree | None) -> None:
        self.node_tree = node_tree


class _MockImage:
    def __init__(self, name: str) -> None:
        self.name = name


class _StubKDTree:
    """Pure-Python stub matching mathutils.kdtree.KDTree interface."""

    def __init__(self, size: int) -> None:
        self._entries: list[tuple[np.ndarray, int]] = []
        self._size = size

    def insert(self, co: tuple[float, float, float], index: int) -> None:
        self._entries.append((np.array(co, dtype=np.float64), index))

    def balance(self) -> None:
        assert len(self._entries) <= self._size

    def find(self, co: tuple[float, float, float]) -> tuple[tuple[float, float, float], int, float]:
        q = np.array(co, dtype=np.float64)
        best_idx = -1
        best_dist = float("inf")
        best_co = (0.0, 0.0, 0.0)
        for p, idx in self._entries:
            d = float(np.linalg.norm(q - p))
            if d < best_dist:
                best_dist = d
                best_idx = idx
                best_co = (float(p[0]), float(p[1]), float(p[2]))
        return best_co, best_idx, best_dist


class _StubBVHTree:
    """Pure-Python stub matching mathutils.bvhtree.BVHTree interface."""

    def __init__(self, verts: np.ndarray, faces: np.ndarray) -> None:
        self._verts = verts
        self._faces = faces
        self._fn, _ = spatial.compute_angle_weighted_normals(verts, faces)

    @classmethod
    def FromPolygons(
        cls,
        vertices: list[tuple[float, float, float]],
        polygons: list[tuple[int, int, int]],
        all_triangles: bool = True,
    ) -> _StubBVHTree:
        assert all_triangles is True
        return cls(np.asarray(vertices, dtype=np.float64), np.asarray(polygons, dtype=np.int32))

    def find_nearest(
        self, co: tuple[float, float, float]
    ) -> tuple[tuple[float, float, float], tuple[float, float, float], int, float]:
        q = np.asarray([co], dtype=np.float64)
        cp, dist, fid = spatial._closest_points_on_triangles_numpy(q, self._verts, self._faces)
        loc = (float(cp[0, 0]), float(cp[0, 1]), float(cp[0, 2]))
        nrm_arr = self._fn[int(fid[0])]
        nrm = (float(nrm_arr[0]), float(nrm_arr[1]), float(nrm_arr[2]))
        return loc, nrm, int(fid[0]), float(dist[0])


def _make_fringe_curves(
    xs: np.ndarray,
    *,
    y_root: float = -0.09,
    y_tip: float = -0.105,
    z_root: float = 0.10,
    z_tip: float = 0.02,
    steps: int = 8,
) -> np.ndarray:
    t = np.linspace(0.0, 1.0, steps, dtype=np.float64)[None, :]
    x = np.broadcast_to(xs[:, None], (len(xs), steps))
    y = np.broadcast_to(y_root + (y_tip - y_root) * t - 0.004 * np.sin(np.pi * t), (len(xs), steps))
    z = np.broadcast_to(z_root + (z_tip - z_root) * t, (len(xs), steps))
    return np.stack([x, y, z], axis=2)


class TestColorSamplingCoverage(unittest.TestCase):
    def test_extract_blender_image_none_and_zero_size(self) -> None:
        self.assertIsNone(extract_blender_image_linear_rgb(None))
        self.assertIsNone(extract_blender_image_linear_rgb(SimpleNamespace(size=(0, 4))))
        self.assertIsNone(extract_blender_image_linear_rgb(SimpleNamespace(size=(4, 0))))

    def test_extract_blender_image_srgb_and_linear_and_3ch(self) -> None:
        raw_rgba = np.array(
            [
                [[0.02, 0.5, 0.8, 1.0], [1.0, 0.0, 0.25, 0.5]],
                [[0.04045, 0.1, 0.9, 1.0], [1.2, -0.1, 0.5, 1.0]],
            ],
            dtype=np.float32,
        )
        srgb_img = SimpleNamespace(
            size=(2, 2),
            channels=4,
            pixels=_MockPixels(raw_rgba),
            colorspace_settings=SimpleNamespace(name="sRGB"),
            is_float=False,
        )
        extracted_srgb = extract_blender_image_linear_rgb(srgb_img)
        assert extracted_srgb is not None
        self.assertEqual(extracted_srgb.shape, (2, 2, 3))
        np.testing.assert_allclose(extracted_srgb, srgb_to_linear(raw_rgba[..., :3]), atol=1e-6)

        for cs_name, is_float in [
            ("Linear Rec.709", False),
            ("Non-Color", False),
            ("Raw", False),
            ("sRGB", True),
        ]:
            with self.subTest(cs_name=cs_name, is_float=is_float):
                lin_img = SimpleNamespace(
                    size=(2, 2),
                    channels=0,  # defaults to 4
                    pixels=_MockPixels(raw_rgba),
                    colorspace_settings=SimpleNamespace(name=cs_name),
                    is_float=is_float,
                )
                extracted = extract_blender_image_linear_rgb(lin_img)
                assert extracted is not None
                np.testing.assert_allclose(extracted, raw_rgba[..., :3], atol=1e-6)

        raw_rgb = raw_rgba[..., :3].copy()
        rgb_img = SimpleNamespace(
            size=(2, 2),
            channels=3,
            pixels=_MockPixels(raw_rgb),
            colorspace_settings=None,
            is_float=False,
        )
        extracted_3ch = extract_blender_image_linear_rgb(rgb_img)
        assert extracted_3ch is not None
        self.assertEqual(extracted_3ch.shape, (2, 2, 3))
        np.testing.assert_allclose(extracted_3ch, srgb_to_linear(raw_rgb), atol=1e-6)

    def test_find_material_diffuse_image_discovery_and_trace(self) -> None:
        self.assertIsNone(find_material_diffuse_image(None))
        self.assertIsNone(find_material_diffuse_image(SimpleNamespace(data=None)))
        self.assertEqual(find_material_diffuse_images(None), {})
        self.assertEqual(find_material_diffuse_images(SimpleNamespace(data=None)), {})

        img_linked = _MockImage("linked_color.png")
        tex_linked = _MockNode("TEX_IMAGE", image=img_linked)
        mix_node = _MockNode(
            "MIX_RGB",
            inputs={"Color1": _MockSocket(None), "Color2": _MockSocket(tex_linked)},
        )
        bsdf = _MockNode("BSDF_PRINCIPLED", inputs={"Base Color": _MockSocket(mix_node)})
        mat_linked = _MockMaterial(_MockNodeTree([bsdf, mix_node, tex_linked]))

        # Multi-hop trace succeeds through empty socket + intermediate node.
        obj_linked = SimpleNamespace(
            data=SimpleNamespace(materials=[None, _MockMaterial(None), mat_linked])
        )
        self.assertIs(find_material_diffuse_image(obj_linked), img_linked)

        # Trace returns None on None node, max_depth exhaustion, and unlinked chain.
        self.assertIsNone(_trace_linked_image(None, max_depth=6))
        self.assertIsNone(_trace_linked_image(tex_linked, max_depth=0))
        deep = tex_linked
        for _ in range(7):
            deep = _MockNode("MIX_RGB", inputs={"Color": _MockSocket(deep)})
        self.assertIsNone(_trace_linked_image(deep, max_depth=6))

        # BSDF with linked node that yields no image falls through to unlinked scan.
        dead_bsdf = _MockNode("BSDF_DIFFUSE", inputs={"Color": _MockSocket(_MockNode("VALUE"))})
        img_generic = _MockImage("sheet_01.png")
        img_albedo = _MockImage("hair_albedo.png")
        tex_empty = _MockNode("TEX_IMAGE", image=None)
        tex_generic = _MockNode("TEX_IMAGE", image=img_generic)
        tex_albedo = _MockNode("TEX_IMAGE", image=img_albedo)
        mat_unlinked = _MockMaterial(_MockNodeTree([dead_bsdf, tex_empty, tex_generic, tex_albedo]))
        obj_unlinked = SimpleNamespace(data=SimpleNamespace(materials=[mat_unlinked]))
        self.assertIs(find_material_diffuse_image(obj_unlinked), img_albedo)

        # Generic fallback returned when no diffuse token matches.
        mat_fallback = _MockMaterial(_MockNodeTree([tex_empty, tex_generic]))
        obj_fallback = SimpleNamespace(data=SimpleNamespace(materials=[mat_fallback]))
        self.assertIs(find_material_diffuse_image(obj_fallback), img_generic)

        # Multi-slot returns independent per-slot images, preserving slot indices.
        mat_empty = _MockMaterial(_MockNodeTree([dead_bsdf, tex_empty]))
        multi_obj = SimpleNamespace(
            data=SimpleNamespace(materials=[mat_empty, mat_fallback, None, mat_linked])
        )
        self.assertEqual(
            find_material_diffuse_images(multi_obj),
            {1: img_generic, 3: img_linked},
        )

    def test_sample_card_textures_variants_and_errors(self) -> None:
        tex0 = np.array(
            [
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                [[0.0, 0.0, 1.0], [1.0, 1.0, 0.0]],
            ],
            dtype=np.float32,
        )
        tex1 = np.full((2, 2, 3), 0.25, dtype=np.float32)
        tex_fb = np.full((2, 2, 3), 0.75, dtype=np.float32)

        uvs_2d = np.array([[0.0, 0.0], [0.0, 0.0], [0.5, 0.5], [0.2, 0.2]], dtype=np.float32)
        # Single ndarray with origin_bottom_left=False flips V.
        single_out = sample_card_textures(
            tex0, np.array([0, 1, 2, 3]), {}, uvs_2d, origin_bottom_left=False
        )
        expected_single = bilinear_sample_image(tex0, uvs_2d, origin_bottom_left=False)
        np.testing.assert_allclose(single_out, expected_single, atol=1e-6)

        # Dict with fallback slot -1 and missing card mapping (defaults to slot 0).
        card_ids = np.array([10, 20, 30, 40], dtype=np.int32)
        card_mat_map = {20: 1, 30: 99}  # 10->0, 40->0, 20->1, 30->fallback(-1)
        out = sample_card_textures({0: tex0, 1: tex1, -1: tex_fb}, card_ids, card_mat_map, uvs_2d)
        np.testing.assert_allclose(out[0], tex0[0, 0], atol=1e-6)
        np.testing.assert_allclose(out[1], tex1[0, 0], atol=1e-6)
        np.testing.assert_allclose(out[2], tex_fb[0, 0], atol=1e-6)
        np.testing.assert_allclose(out[3], bilinear_sample_image(tex0, uvs_2d[3:4])[0], atol=1e-6)

        # 3D UV shape [N, S, 2] works when card_ids has shape (N,).
        uvs_3d = np.broadcast_to(uvs_2d[:, None, :], (4, 3, 2)).copy()
        out_3d = sample_card_textures({0: tex0, 1: tex1}, card_ids, {20: 1, 30: 99}, uvs_3d)
        self.assertEqual(out_3d.shape, (4, 3, 3))
        # Without slot -1, fallback is first dict value (tex0).
        np.testing.assert_allclose(out_3d[2, 0], bilinear_sample_image(tex0, uvs_2d[2:3])[0], atol=1e-6)

        with self.assertRaises(ValueError):
            sample_card_textures({}, card_ids, {}, uvs_2d)
        with self.assertRaises(ValueError):
            sample_card_textures("not_an_image", card_ids, {}, uvs_2d)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            sample_card_textures({0: tex0}, card_ids, {}, np.zeros((4, 3), dtype=np.float32))
        with self.assertRaises(ValueError):
            sample_card_textures({0: tex0}, np.array([1, 2]), {}, uvs_2d)


class TestSpatialCoverage(unittest.TestCase):
    def test_empty_guards_point_cloud_and_mesh_query(self) -> None:
        empty_pc = spatial.PointCloudIndex(np.empty((0, 3), dtype=np.float64))
        d, idx = empty_pc.query_distances(np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]))
        np.testing.assert_array_equal(d, np.zeros(2))
        np.testing.assert_array_equal(idx, np.zeros(2, dtype=np.int32))

        pc = spatial.PointCloudIndex(np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]))
        d_empty, idx_empty = pc.query_distances(np.empty((0, 3), dtype=np.float64))
        self.assertEqual(d_empty.shape, (0,))
        self.assertEqual(idx_empty.shape, (0,))

        empty_mesh = spatial.TriangleMeshQuery(
            np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int32)
        )
        cp, sd, nrm, fid = empty_mesh.nearest_surface(np.array([[0.0, 0.0, 1.0]]))
        np.testing.assert_array_equal(cp, np.zeros((1, 3)))
        np.testing.assert_array_equal(sd, np.zeros(1))
        np.testing.assert_array_equal(nrm, np.array([[0.0, 0.0, 1.0]]))
        np.testing.assert_array_equal(fid, np.zeros(1, dtype=np.int32))
        uv_empty = empty_mesh.sample_barycentric_uvs(
            np.array([[0.0, 0.0, 1.0]]), np.empty((0, 2), dtype=np.float32)
        )
        self.assertEqual(uv_empty.shape, (1, 2))
        np.testing.assert_array_equal(uv_empty, np.zeros((1, 2), dtype=np.float32))

        verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        faces = np.array([[0, 1, 2]], dtype=np.int32)
        mesh = spatial.TriangleMeshQuery(verts, faces)
        cp0, sd0, nrm0, fid0 = mesh.nearest_surface(np.empty((0, 3)))
        self.assertEqual(cp0.shape, (0, 3))
        self.assertEqual(sd0.shape, (0,))
        self.assertEqual(nrm0.shape, (0, 3))
        self.assertEqual(fid0.shape, (0,))
        self.assertEqual(mesh.sample_barycentric_uvs(np.empty((0, 3)), np.zeros((3, 2))).shape, (0, 2))

    def test_all_seven_voronoi_regions_and_degenerate_triangle(self) -> None:
        verts = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]], dtype=np.float64)
        faces = np.array([[0, 1, 2]], dtype=np.int32)
        queries = np.array(
            [
                [0.4, 0.4, 1.0],   # interior
                [1.0, -1.0, 0.5],  # edge AB
                [1.5, 1.5, 0.0],   # edge BC
                [-1.0, 1.0, -0.5], # edge CA
                [-1.0, -1.0, 0.0], # vertex A
                [3.0, -0.5, 0.0],  # vertex B
                [-0.5, 3.0, 0.0],  # vertex C
            ],
            dtype=np.float64,
        )
        expected = np.array(
            [
                [0.4, 0.4, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [0.0, 2.0, 0.0],
            ],
            dtype=np.float64,
        )
        cp, dists, fids = spatial._closest_points_on_triangles_numpy(queries, verts, faces)
        np.testing.assert_allclose(cp, expected, atol=1e-12)
        np.testing.assert_allclose(dists, np.linalg.norm(queries - expected, axis=1), atol=1e-12)
        np.testing.assert_array_equal(fids, np.zeros(len(queries), dtype=np.int32))

        # Degenerate zero-area triangle must stay finite and match closest vertex/segment.
        deg_verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=np.float64)
        deg_q = np.array([[0.5, 1.0, 0.0], [-1.0, 0.0, 0.0], [3.0, 0.0, 0.0]], dtype=np.float64)
        deg_cp, deg_d, _ = spatial._closest_points_on_triangles_numpy(deg_q, deg_verts, faces)
        self.assertTrue(np.isfinite(deg_cp).all())
        self.assertTrue(np.isfinite(deg_d).all())
        np.testing.assert_allclose(deg_cp[0], [0.5, 0.0, 0.0], atol=1e-12)

    def test_pseudonormal_selection_and_zero_normal_fallback(self) -> None:
        # Two triangles sharing edge (1, 2) forming a right-angle tent.
        verts = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [1.0, 1.0, 1.0],
            ],
            dtype=np.float64,
        )
        faces = np.array([[0, 1, 2], [2, 1, 3]], dtype=np.int32)
        mesh = spatial.TriangleMeshQuery(verts, faces)

        # Interior query uses face normal; edge/vertex query uses interpolated pseudonormal.
        queries = np.array(
            [
                [0.2, 0.2, 0.5],   # interior above face 0 (signed > 0)
                [0.2, 0.2, -0.5],  # interior below face 0 (signed < 0)
                [0.5, 0.5, 0.5],   # near shared edge (1, 2)
                [0.0, 0.0, 0.2],   # at vertex 0
            ],
            dtype=np.float64,
        )
        _, sd, nrm, fids = mesh.nearest_surface(queries)
        self.assertGreater(sd[0], 0.0)
        self.assertLess(sd[1], 0.0)
        np.testing.assert_allclose(nrm[0], mesh.face_nrm[fids[0]], atol=1e-12)
        # Edge pseudonormal blends both triangles and differs from pure face 0 normal.
        self.assertGreater(np.linalg.norm(nrm[2] - mesh.face_nrm[0]), 0.1)

        # Force zero vertex normals to exercise face-normal fallback branch.
        mesh.vert_nrm[:] = 0.0
        _, _, nrm_fb, fids_fb = mesh.nearest_surface(queries[[2, 3]])
        np.testing.assert_allclose(nrm_fb, mesh.face_nrm[fids_fb], atol=1e-12)

    def test_mathutils_fast_path_parity_with_numpy(self) -> None:
        rng = np.random.default_rng(7)
        cloud = rng.normal(size=(32, 3))
        queries = rng.normal(size=(16, 3))

        verts = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [1.0, 1.0, 0.4],
            ],
            dtype=np.float64,
        )
        faces = np.array([[0, 1, 2], [2, 1, 3]], dtype=np.int32)
        vert_uvs = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=np.float32)

        with (
            patch.object(spatial, "HAS_MATHUTILS", False),
            patch.object(spatial, "_KDTree", None),
            patch.object(spatial, "_BVHTree", None),
        ):
            np_dists, np_idxs = spatial.PointCloudIndex(cloud).query_distances(queries)
            np_mesh = spatial.TriangleMeshQuery(verts, faces)
            np_surf = np_mesh.nearest_surface(queries)
            np_uvs = np_mesh.sample_barycentric_uvs(queries, vert_uvs)

        with (
            patch.object(spatial, "HAS_MATHUTILS", True),
            patch.object(spatial, "_KDTree", _StubKDTree),
            patch.object(spatial, "_BVHTree", _StubBVHTree),
        ):
            mu_pc = spatial.PointCloudIndex(cloud)
            self.assertIsNotNone(mu_pc._kd)
            mu_dists, mu_idxs = mu_pc.query_distances(queries)
            mu_mesh = spatial.TriangleMeshQuery(verts, faces)
            self.assertIsNotNone(mu_mesh._bvh)
            mu_surf = mu_mesh.nearest_surface(queries)
            mu_uvs = mu_mesh.sample_barycentric_uvs(queries, vert_uvs)

        np.testing.assert_allclose(mu_dists, np_dists, atol=1e-12)
        np.testing.assert_array_equal(mu_idxs, np_idxs)
        for mu_arr, np_arr in zip(mu_surf, np_surf):
            np.testing.assert_allclose(mu_arr, np_arr, atol=1e-12)
        np.testing.assert_allclose(mu_uvs, np_uvs, atol=1e-6)


class TestFringeLayersCoverage(unittest.TestCase):
    def test_fringe_layers_spec_validation(self) -> None:
        base = {"tip_min": (-0.05, -0.15, -0.02), "tip_max": (0.05, -0.05, 0.08)}
        bad_cases: list[dict[str, Any]] = [
            {"tip_min": (-0.05, -0.15)},  # wrong shape
            {"tip_max": (0.05, -0.05, 0.08, 0.0)},  # wrong shape
            {"tip_min": (0.05, -0.15, -0.02)},  # lo >= hi
            {"pitch": float("nan")},
            {"pitch": 0.0},
            {"height": -0.001},
            {"sweep": -0.001},
            {"stagger": -0.001},
            {"wisps": 1.1},
            {"start": 1.0},
            {"radius": 0.0},
            {"tip_body": 2.5},
            {"brightness": 0.0},
            {"contrast": -0.1},
            {"fuzz": 1.2},
            {"max_shift": 0.0},
            {"seed": -1},
            {"seed": True},
            {"seed": 1.5},
            {"head_radius": 0.0},
            {"head_radius": float("inf")},
        ]
        for override in bad_cases:
            with self.subTest(override=override), self.assertRaises(ValueError):
                FringeLayers(**{**base, **override})

    def test_layer_fringe_input_validation(self) -> None:
        spec = FringeLayers(tip_min=(-0.05, -0.15, -0.02), tip_max=(0.05, -0.05, 0.08))
        good = _make_fringe_curves(np.linspace(-0.02, 0.02, 4))

        # Bad points shapes / steps / non-finite
        for bad_pts in [
            np.zeros((4, 3)),
            np.zeros((4, 6, 2)),
            np.zeros((4, 2, 3)),
            np.where(np.arange(good.size).reshape(good.shape) == 0, np.nan, good),
        ]:
            with self.assertRaises(ValueError):
                layer_fringe(bad_pts, spec)

        # Bad curve_ids: wrong shape, float dtype, duplicates
        for bad_ids in [
            np.arange(3),
            np.arange(4, dtype=np.float32),
            np.array([0, 1, 1, 2], dtype=np.int32),
        ]:
            with self.assertRaises(ValueError):
                layer_fringe(good, spec, curve_ids=bad_ids)

        # Bad protection: wrong shape, non-finite
        with self.assertRaises(ValueError):
            layer_fringe(good, spec, protection=np.zeros((4, 3)))
        bad_prot = np.zeros((4, good.shape[1]), dtype=np.float64)
        bad_prot[0, 0] = np.inf
        with self.assertRaises(ValueError):
            layer_fringe(good, spec, protection=bad_prot)

    def test_layer_fringe_empty_protection_and_permutation_invariance(self) -> None:
        spec = FringeLayers(
            tip_min=(-0.05, -0.15, -0.02),
            tip_max=(0.05, -0.05, 0.08),
            wisps=0.25,
            height=0.008,  # also exercises max_shift clamping
            max_shift=0.003,
        )
        # All curves outside tip box -> early zero return.
        outside = _make_fringe_curves(np.array([0.2, 0.3]))
        delta0, rad0, col0, fuzz0, layer0 = layer_fringe(outside, spec)
        np.testing.assert_array_equal(delta0, np.zeros_like(outside))
        np.testing.assert_array_equal(rad0, np.ones((2, outside.shape[1])))
        np.testing.assert_array_equal(col0, np.ones((2, outside.shape[1])))
        np.testing.assert_array_equal(fuzz0, np.zeros((2, outside.shape[1]), dtype=np.float32))
        np.testing.assert_array_equal(layer0, np.full(2, -1, dtype=np.int32))

        curves = _make_fringe_curves(np.linspace(-0.03, 0.03, 24))
        # All curves fully protected -> early zero return.
        full_prot = np.ones((len(curves), curves.shape[1]), dtype=np.float64)
        d_full, r_full, c_full, f_full, l_full = layer_fringe(curves, spec, protection=full_prot)
        np.testing.assert_array_equal(d_full, np.zeros_like(curves))
        np.testing.assert_array_equal(r_full, np.ones((len(curves), curves.shape[1])))
        np.testing.assert_array_equal(c_full, np.ones((len(curves), curves.shape[1])))
        np.testing.assert_array_equal(f_full, np.zeros((len(curves), curves.shape[1]), dtype=np.float32))
        np.testing.assert_array_equal(l_full, np.full(len(curves), -1, dtype=np.int32))

        # Partial protection cleanly attenuates delta, radius, color, and fuzz.
        d_raw, r_raw, c_raw, f_raw, l_raw = layer_fringe(curves, spec)
        self.assertEqual(set(l_raw.tolist()), {0, 1, 2})
        self.assertLessEqual(float(np.linalg.norm(d_raw, axis=2).max()), spec.max_shift + 1e-12)

        prot = np.full((len(curves), curves.shape[1]), 0.5, dtype=np.float64)
        prot[0, :] = 1.0  # fully protected single curve
        d_half, r_half, c_half, f_half, l_half = layer_fringe(curves, spec, protection=prot)
        self.assertEqual(l_half[0], -1)
        np.testing.assert_allclose(d_half[0], 0.0, atol=1e-12)
        np.testing.assert_allclose(r_half[0], 1.0, atol=1e-12)
        np.testing.assert_allclose(c_half[0], 1.0, atol=1e-12)
        np.testing.assert_allclose(f_half[0], 0.0, atol=1e-12)

        # Remaining curve ordering matches when curve 0 is excluded only via row subset.
        sub_d, sub_r, sub_c, sub_f, _ = layer_fringe(
            curves[1:],
            spec,
            curve_ids=np.arange(1, len(curves)),
            protection=np.full((len(curves) - 1, 8), 0.5),
        )
        np.testing.assert_allclose(d_half[1:], sub_d, atol=1e-12)
        np.testing.assert_allclose(r_half[1:], sub_r, atol=1e-12)
        np.testing.assert_allclose(c_half[1:], sub_c, atol=1e-12)
        np.testing.assert_allclose(f_half[1:], sub_f, atol=1e-6)

        # Non-default curve_ids permutation invariance.
        ids = np.arange(len(curves), dtype=np.int32) * 3 + 100
        perm = np.random.default_rng(19).permutation(len(curves))
        out_orig = layer_fringe(curves, spec, curve_ids=ids)
        out_perm = layer_fringe(curves[perm], spec, curve_ids=ids[perm])
        for orig_arr, perm_arr in zip(out_orig, out_perm):
            np.testing.assert_allclose(perm_arr, orig_arr[perm], atol=1e-12)


if __name__ == "__main__":
    unittest.main()
