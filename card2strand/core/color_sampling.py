"""Pure-NumPy bilinear UV color sampling & Blender Image extraction helpers."""
from __future__ import annotations

from typing import Any

import numpy as np


def srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    """Convert sRGB float array in [0, 1] to scene-linear RGB."""
    c = np.clip(np.asarray(rgb, dtype=np.float32), 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4)).astype(np.float32)


def bilinear_sample_image(
    img_rgb: np.ndarray,
    uvs: np.ndarray,
    *,
    origin_bottom_left: bool = True,
) -> np.ndarray:
    """Bilinearly sample an [H, W, 3] float32 image at UV coordinates in [0, 1]^2.

    Args:
        img_rgb: Image array of shape [H, W, 3], float32 in [0, 1].
        uvs: UV coordinates of shape [..., 2].
        origin_bottom_left: True for Blender `Image.pixels` (row 0 = bottom, v = 0);
            False for PIL/PNG top-down arrays (row 0 = top, v = 1).
    """
    h, w, _ = img_rgb.shape
    u = np.mod(uvs[..., 0], 1.0)
    v = np.mod(uvs[..., 1], 1.0)
    if not origin_bottom_left:
        v = 1.0 - v

    fx = u * (w - 1)
    fy = v * (h - 1)
    x0 = np.clip(np.floor(fx).astype(np.int32), 0, w - 1)
    y0 = np.clip(np.floor(fy).astype(np.int32), 0, h - 1)
    x1 = np.clip(x0 + 1, 0, w - 1)
    y1 = np.clip(y0 + 1, 0, h - 1)

    wx = (fx - x0)[..., None]
    wy = (fy - y0)[..., None]

    c00 = img_rgb[y0, x0]
    c10 = img_rgb[y0, x1]
    c01 = img_rgb[y1, x0]
    c11 = img_rgb[y1, x1]

    bot = c00 * (1.0 - wx) + c10 * wx
    top = c01 * (1.0 - wx) + c11 * wx
    return (bot * (1.0 - wy) + top * wy).astype(np.float32)


def extract_blender_image_linear_rgb(image: Any) -> np.ndarray | None:
    """Read a Blender `bpy.types.Image` into a scene-linear [H, W, 3] float32 array (bottom-left origin)."""
    if image is None:
        return None
    w, h = int(image.size[0]), int(image.size[1])
    if w <= 0 or h <= 0:
        return None

    channels = int(getattr(image, "channels", 4)) or 4
    buf = np.empty(w * h * channels, dtype=np.float32)
    image.pixels.foreach_get(buf)
    arr = buf.reshape(h, w, channels)
    rgb = arr[..., :3].copy()

    cs_name = ""
    if hasattr(image, "colorspace_settings") and image.colorspace_settings is not None:
        cs_name = str(image.colorspace_settings.name).casefold()
    # Blender Image.pixels stores raw encoded pixel values (sRGB for PNG/JPG, linear for EXR)
    is_linear = ("linear" in cs_name) or ("non-color" in cs_name) or ("raw" in cs_name) or bool(getattr(image, "is_float", False))
    if not is_linear:
        rgb = srgb_to_linear(rgb)
    return rgb


def find_material_diffuse_image(mesh_obj: Any) -> Any | None:
    """Auto-discover the primary Base Color / diffuse `TEX_IMAGE` on a Blender mesh object."""
    if mesh_obj is None or getattr(mesh_obj, "data", None) is None:
        return None
    materials = getattr(mesh_obj.data, "materials", None) or []
    fallback_img = None

    for mat in materials:
        if mat is None or not getattr(mat, "use_nodes", False) or mat.node_tree is None:
            continue
        nodes = mat.node_tree.nodes

        # 1) Follow Principled BSDF Base Color link first
        for node in nodes:
            if node.type in ("BSDF_PRINCIPLED", "BSDF_DIFFUSE"):
                inp = node.inputs.get("Base Color") or node.inputs.get("Color")
                if inp is not None and inp.is_linked:
                    img = _trace_linked_image(inp.links[0].from_node, max_depth=6)
                    if img is not None:
                        return img

        # 2) Otherwise scan TEX_IMAGE nodes preferring diffuse/albedo names
        for node in nodes:
            if node.type == "TEX_IMAGE" and node.image is not None:
                name_lc = node.image.name.casefold()
                if any(tok in name_lc for tok in ("hair_d", "diffuse", "albedo", "basecolor", "color", "_d.")):
                    return node.image
                if fallback_img is None:
                    fallback_img = node.image

    return fallback_img


def _trace_linked_image(node: Any, max_depth: int = 6) -> Any | None:
    if node is None or max_depth <= 0:
        return None
    if node.type == "TEX_IMAGE" and getattr(node, "image", None) is not None:
        return node.image
    for inp in getattr(node, "inputs", ()):
        if inp.is_linked:
            found = _trace_linked_image(inp.links[0].from_node, max_depth=max_depth - 1)
            if found is not None:
                return found
    return None
