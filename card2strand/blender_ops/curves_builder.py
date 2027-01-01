"""Create native Blender 4.2+/5.3+ CURVES data-blocks from generated strand tensors."""
from __future__ import annotations

from typing import Any

import bpy
import numpy as np


def previous_output(name: str, replace_existing: bool) -> bpy.types.Object | None:
    obj = bpy.data.objects.get(name) if replace_existing else None
    if obj and (obj.type != "CURVES" or not obj.get("c2s_generated") or obj.library or obj.override_library):
        raise ValueError(f"'{name}' is not a local Card2Strand output. Choose a new Output Name.")
    return obj


def braid_of(obj: bpy.types.Object) -> bpy.types.Object | None:
    return next((child for child in obj.children if child.get("c2s_plait") and
                 child.get("c2s_generated") and child.type == 'CURVES' and
                 not child.library and not child.override_library), None)


def remove_output(obj: bpy.types.Object) -> None:
    """Only dispose of generated, unshared data owned by this output."""
    braid = braid_of(obj)
    if braid is not None:
        remove_output(braid)
    data = obj.data
    groups = [m.node_group for m in obj.modifiers if m.type == "NODES" and m.node_group
              and m.node_group.get("c2s_generated")]
    materials = [m for m in data.materials if m and m.get("c2s_generated")]
    bpy.data.objects.remove(obj, do_unlink=True)
    if not data.users:
        bpy.data.hair_curves.remove(data)
    for group in groups:
        if not group.users:
            bpy.data.node_groups.remove(group)
    for mat in materials:
        if not mat.users:
            bpy.data.materials.remove(mat)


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

    previous = previous_output(name, replace_existing)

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
    obj["c2s_generated"] = True
    target_col = collection or bpy.context.collection or bpy.context.scene.collection
    target_col.objects.link(obj)
    if previous:
        remove_output(previous)
        obj.name = curves_data.name = name
    return obj
