"""Public façade for Card2Strand geometry, topology, and spatial query helpers.

Re-exports the split implementations from:
  - ``card2strand.core.spatial``: angle-weighted normals, barycentric weights,
    `PointCloudIndex`, and `TriangleMeshQuery`.
  - ``card2strand.core.islands``: `CardMesh`, vectorized connected components,
    seam pairing, and hair-card island classification.
"""
from __future__ import annotations

from .islands import (
    CardMesh,
    _seam_neighbors,
    classify_hair_islands,
    connected_components_from_faces,
)
from .spatial import (
    HAS_MATHUTILS,
    PointCloudIndex,
    TriangleMeshQuery,
    _barycentric_weights_batch,
    _closest_points_on_triangles_numpy,
    compute_angle_weighted_normals,
)

__all__ = [
    "HAS_MATHUTILS",
    "CardMesh",
    "PointCloudIndex",
    "TriangleMeshQuery",
    "_barycentric_weights_batch",
    "_closest_points_on_triangles_numpy",
    "_seam_neighbors",
    "classify_hair_islands",
    "compute_angle_weighted_normals",
    "connected_components_from_faces",
]
