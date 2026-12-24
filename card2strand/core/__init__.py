"""Core pure-NumPy Card-to-Strand algorithms (zero third-party dependencies)."""
from .color_sampling import (
    bilinear_sample_image,
    extract_blender_image_linear_rgb,
    find_material_diffuse_image,
    srgb_to_linear,
)
from .generator import (
    GenerationConfig,
    compute_smooth_curl_noise,
    extract_card_guide,
    generate_strands_from_card_meshes,
    sample_halton_disk,
)
from .geometry import (
    CardMesh,
    PointCloudIndex,
    TriangleMeshQuery,
    classify_hair_islands,
    compute_angle_weighted_normals,
    connected_components_from_faces,
)

__all__ = [
    "CardMesh",
    "GenerationConfig",
    "PointCloudIndex",
    "TriangleMeshQuery",
    "bilinear_sample_image",
    "classify_hair_islands",
    "compute_angle_weighted_normals",
    "compute_smooth_curl_noise",
    "connected_components_from_faces",
    "extract_blender_image_linear_rgb",
    "extract_card_guide",
    "find_material_diffuse_image",
    "generate_strands_from_card_meshes",
    "sample_halton_disk",
    "srgb_to_linear",
]
