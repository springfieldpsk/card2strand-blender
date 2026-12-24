"""Create native Blender 4.2+/5.3+ CURVES data-blocks from generated strand tensors."""
from __future__ import annotations

from typing import Any

import bpy
import numpy as np


def create_hair_curves_object(
    name: str,
    result: dict[str, Any],
    *,
    collection: bpy.types.Collection | None = None,
    replace_existing: bool = True,
    surface_object: bpy.types.Object | None = None,
    material: bpy.types.Material | None = None,
) -> bpy.types.Object:
    """Build a native Blender `CURVES` object populated with all volumetric hair attributes.

    Attributes written:
      - `position` (FLOAT_VECTOR, POINT): 3D strand control point positions.
      - `radius` (FLOAT, POINT): tapered strand render radius in meters.
      - `curve_type` (INT8, CURVE): POLY (0) for exact 1:1 control point fidelity.
      - `curve_id` (INT, CURVE): deterministic strand index for flicker-free shading.
      - `card_id` (INT, CURVE): source UV-island identifier.
      - `is_flyaway` (BOOLEAN, CURVE): flyaway strand mask.
      - `hair_uv` (FLOAT2, POINT): sampled source card UV (when available).
      - `hair_color` (FLOAT_COLOR, POINT): scene-linear RGBA texture color (when available).
    """
    positions = np.asarray(result["positions"], dtype=np.float32)
    radii = np.asarray(result["strand_radii"], dtype=np.float32)
    card_ids = np.asarray(result["card_ids"], dtype=np.int32)
    is_flyaway = np.asarray(result["is_flyaway"], dtype=np.bool_)
    strand_uvs = result.get("strand_uvs")
    strand_colors = result.get("strand_colors")

    n_strands, m_points, _ = positions.shape

    if replace_existing and name in bpy.data.objects:
        old_obj = bpy.data.objects[name]
        old_data = old_obj.data
        bpy.data.objects.remove(old_obj, do_unlink=True)
        if old_data is not None and old_data.users == 0:
            if hasattr(bpy.data, "hair_curves") and old_data.name in bpy.data.hair_curves:
                bpy.data.hair_curves.remove(old_data)

    curves_data = bpy.data.hair_curves.new(name=name)
    curves_data.add_curves([int(m_points)] * int(n_strands))

    # 1. Positions
    curves_data.attributes["position"].data.foreach_set("vector", positions.reshape(-1))

    # 2. Per-point radius
    if "radius" in curves_data.attributes:
        rad_attr = curves_data.attributes["radius"]
    else:
        rad_attr = curves_data.attributes.new(name="radius", type="FLOAT", domain="POINT")
    rad_attr.data.foreach_set("value", radii.reshape(-1))

    # 3. Force POLY curve type
    if "curve_type" in curves_data.attributes:
        curves_data.attributes["curve_type"].data.foreach_set(
            "value", np.zeros(n_strands, dtype=np.int8)
        )

    # 4. Deterministic curve_id, card_id, is_flyaway
    cid_attr = curves_data.attributes.new(name="curve_id", type="INT", domain="CURVE")
    cid_attr.data.foreach_set("value", np.arange(n_strands, dtype=np.int32))

    card_attr = curves_data.attributes.new(name="card_id", type="INT", domain="CURVE")
    card_attr.data.foreach_set("value", card_ids)

    fly_attr = curves_data.attributes.new(name="is_flyaway", type="BOOLEAN", domain="CURVE")
    fly_attr.data.foreach_set("value", is_flyaway)

    # 5. Optional UV & per-point linear color
    if strand_uvs is not None:
        uv_arr = np.asarray(strand_uvs, dtype=np.float32)
        uv_attr = curves_data.attributes.new(name="hair_uv", type="FLOAT2", domain="POINT")
        uv_attr.data.foreach_set("vector", uv_arr.reshape(-1))

    if strand_colors is not None:
        rgb = np.asarray(strand_colors, dtype=np.float32)
        rgba = np.ones((n_strands, m_points, 4), dtype=np.float32)
        rgba[..., :3] = np.clip(rgb, 0.0, 10.0)
        col_attr = curves_data.attributes.new(name="hair_color", type="FLOAT_COLOR", domain="POINT")
        col_attr.data.foreach_set("color", rgba.reshape(-1))

    if surface_object is not None and surface_object.type == "MESH":
        curves_data.surface = surface_object

    if material is not None:
        curves_data.materials.append(material)

    obj = bpy.data.objects.new(name, curves_data)
    target_col = collection or bpy.context.collection or bpy.context.scene.collection
    target_col.objects.link(obj)
    return obj
