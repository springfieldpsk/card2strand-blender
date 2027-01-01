"""Core pure-NumPy Card-to-Strand algorithms (zero third-party dependencies)."""
from .color_sampling import (
    bilinear_sample_image,
    extract_blender_image_linear_rgb,
    find_material_diffuse_image,
    find_material_diffuse_images,
    sample_card_textures,
    srgb_to_linear,
)
from .crown import comb_dome
from .fringe_layers import FringeLayers, layer_fringe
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
from .isoline import trace_isolines
from .regions import allocate, head_layout, trace_regions
from .strand_volume import StrandVolume, project_volume, volume_offsets

__all__ = [
    "CardMesh",
    "FringeLayers",
    "StrandVolume",
    "GenerationConfig",
    "PointCloudIndex",
    "TriangleMeshQuery",
    "bilinear_sample_image",
    "classify_hair_islands",
    "allocate",
    "comb_dome",
    "head_layout",
    "trace_regions",
    "compute_angle_weighted_normals",
    "compute_smooth_curl_noise",
    "connected_components_from_faces",
    "extract_blender_image_linear_rgb",
    "extract_card_guide",
    "find_material_diffuse_image",
    "find_material_diffuse_images",
    "generate_strands_from_card_meshes",
    "layer_fringe",
    "project_volume",
    "sample_card_textures",
    "sample_halton_disk",
    "srgb_to_linear",
    "trace_isolines",
    "volume_offsets",
]
