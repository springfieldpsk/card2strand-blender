"""Shared helper functions for Card2Strand Blender operators."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import bpy
from mathutils import Vector
import numpy as np

from .blender_ops import (
    build_principled_hair_material,
    estimate_head_center_world,
    extract_hair_mesh_world,
    extract_simple_mesh_world,
)
from .blender_ops.live_groom import _evaluated, _read
from .core import (
    classify_hair_islands,
    extract_blender_image_linear_rgb,
    find_material_diffuse_image,
    find_material_diffuse_images,
)
from .core.pigment import calibrate
from .core.regions import estimate_origin, head_layout


def _resolve_source_mesh(context: bpy.types.Context, settings: Any) -> bpy.types.Object | None:
    if settings.source_mesh is not None and settings.source_mesh.type == "MESH":
        return settings.source_mesh
    active = context.active_object
    if active is not None and active.type == "MESH":
        return active
    return None


def _resolve_curves_obj(context: bpy.types.Context, settings: Any) -> bpy.types.Object | None:
    if settings.export_curves_obj is not None and settings.export_curves_obj.type == "CURVES":
        return settings.export_curves_obj
    active = context.active_object
    if active is not None and active.type == "CURVES":
        return active
    return None


def _extract_and_classify(
    context: bpy.types.Context, settings: Any
) -> tuple[
    bpy.types.Object,
    list[Any],
    dict[str, Any],
    tuple[np.ndarray, np.ndarray] | None,
    tuple[np.ndarray, np.ndarray] | None,
    np.ndarray,
    Any,
    np.ndarray,
]:
    source_obj = _resolve_source_mesh(context, settings)
    if source_obj is None:
        raise ValueError("Select a MESH object or assign 'Hair Cards Mesh' first.")

    live = settings.pipeline == "NEXT_GEN"
    flow = settings.flow_attribute.strip() if live and settings.flow_axis == "FIELD" else ""
    if live and settings.flow_axis == "FIELD" and not flow:
        raise ValueError("Specify a Float point attribute for transverse flow.")
    hair_data = extract_hair_mesh_world(
        source_obj,
        uv_layer_name=settings.uv_layer_name,
        flow_attribute=flow,
        use_evaluated=live or settings.use_evaluated_mesh,
    )
    scalp_data = extract_simple_mesh_world(
        None if live else settings.scalp_mesh,
        use_evaluated=settings.use_evaluated_mesh,
    )
    collider_data = extract_simple_mesh_world(
        None if live else settings.collider_mesh,
        use_evaluated=settings.use_evaluated_mesh,
    )
    head_center = estimate_head_center_world(
        hair_data["vertices"],
        scalp_mesh=scalp_data,
        collider_mesh=collider_data,
        head_center_obj=settings.head_center_obj,
    )

    if live and settings.head_center_obj is None and settings.smart_filter:
        face_points = None
        if settings.collider_mesh is not None:
            face_data = extract_simple_mesh_world(settings.collider_mesh, use_evaluated=True)
            if face_data is not None:
                face_points = face_data[0]
        estimate = estimate_origin(hair_data["vertices"], face_points=face_points)
        if estimate is not None:
            head_center = estimate
    cards, topo_report = classify_hair_islands(
        hair_data["vertices"],
        hair_data["faces"],
        hair_data["uvs"],
        hair_data["normals"],
        hair_data["mat_indices"],
        head_center,
        source_indices=hair_data["source_indices"],
        flow=hair_data["flow"],
        require_paired_boundary=live and settings.deduplicate_inner_shells,
        deduplicate_inner_shells=settings.deduplicate_inner_shells,
        skip_crown_cap=settings.skip_crown_cap,
        min_tris=settings.min_island_tris,
        min_length_m=settings.min_lock_length_mm * 1e-3,
        seam_shared_verts_threshold=settings.seam_shared_verts,
        outward_dot_threshold=settings.outward_dot_threshold,
    )
    if live and hair_data["uvs"] is None and not flow:
        raise ValueError("Next Gen needs UVs or a flow attribute. Use Classic for UV-less hair.")
    layout = None
    rotation = np.eye(3)
    if live and cards:
        if settings.head_center_obj is not None:
            rotation = np.array(settings.head_center_obj.matrix_world.to_quaternion().to_matrix(), float)
        for card in cards:
            card.vertices = (card.vertices - head_center) @ rotation
        layout = head_layout(
            cards,
            radius=settings.head_radius_mm * 0.001,
            smart=settings.smart_filter,
            clean_shells=settings.deduplicate_inner_shells,
            low_cut=settings.low_root_cut,
            partition_cap=settings.generate_crown,
        )
    return source_obj, cards, topo_report, scalp_data, collider_data, head_center, layout, rotation


def _load_card_textures(
    source_obj: bpy.types.Object, settings: Any, live: bool
) -> np.ndarray | dict[int, np.ndarray] | None:
    if not settings.sample_uv_colors:
        return None
    if settings.texture_override is not None:
        return extract_blender_image_linear_rgb(settings.texture_override)
    slot_imgs = find_material_diffuse_images(source_obj)
    if live and len(slot_imgs) > 1:
        return {
            idx: arr
            for idx, img in slot_imgs.items()
            if (arr := extract_blender_image_linear_rgb(img)) is not None
        } or None
    img = next(iter(slot_imgs.values()), None) or find_material_diffuse_image(source_obj)
    return extract_blender_image_linear_rgb(img)


def _material(obj: bpy.types.Object, settings: Any) -> bpy.types.Material:
    base = tuple(settings.fallback_base_color)
    attribute = "hair_color"
    pigment = strength = 0.0
    if obj.get("c2s_socket"):
        strength = settings.color_calibration
        args = strength, settings.color_ev, settings.color_saturation
        attrs = obj.data.attributes
        if attribute in attrs and args != (0.0, 0.0, 1.0):
            rgba = np.empty((len(obj.data.points), 4), np.float32)
            attrs[attribute].data.foreach_get("color", rgba.ravel())
            regions = _read(obj.data, "hair_region") if "hair_region" in attrs else None
            rgba[:, :3], pigment = calibrate(rgba[:, :3], *args, regions=regions)
            attribute = "hair_albedo"
            out = attrs.get(attribute) or attrs.new(attribute, "FLOAT_COLOR", "POINT")
            out.data.foreach_set("color", rgba.ravel())
            obj.data.update_tag()
        elif attribute not in attrs:
            base_arr, pigment = calibrate(np.asarray(base, dtype=np.float32), *args)
            base = (float(base_arr[0]), float(base_arr[1]), float(base_arr[2]))
    window_light_dir = (-0.28, -0.743, 0.603)
    ref = settings.window_light_obj
    if ref is not None:
        if ref.type == "LIGHT" and getattr(ref.data, "type", "") in {"SUN", "AREA", "SPOT"}:
            v = ref.matrix_world.to_3x3() @ Vector((0.0, 0.0, 1.0))
        else:
            origin = (settings.head_center_obj or obj).matrix_world.translation
            v = ref.matrix_world.translation - origin
        if v.length > 1.0e-6:
            window_light_dir = tuple(v.normalized())
    mat = build_principled_hair_material(
        name=f"M_{obj.name}",
        use_hair_color_attr="hair_color" in obj.data.attributes,
        base_color=base,
        color_attribute=attribute,
        calibration=strength,
        pigment=pigment,
        roughness=settings.mat_roughness,
        radial_roughness=settings.mat_radial_roughness,
        coat=settings.mat_coat,
        root_darkening=settings.mat_root_darkening,
        backlit_translucency=settings.mat_backlit_translucency,
        replace_existing=False,
        silk=bool(obj.get("c2s_socket")),
        window_strength=settings.window_strength,
        window_light_dir=window_light_dir,
    )
    mat["c2s_generated"] = True
    return mat


def _audit_frames(scene: bpy.types.Scene, settings: Any) -> list[int]:
    if not settings.audit_frame_range:
        return [scene.frame_current]
    samples = np.linspace(scene.frame_start, scene.frame_end, max(2, settings.audit_samples))
    return sorted(set(np.rint(samples).astype(int).tolist()))


def _sample_range(scene: bpy.types.Scene, frames: list[int], measure: Callable[[], Any]) -> dict[int, Any]:
    current, subframe = scene.frame_current, scene.frame_subframe
    results: dict[int, Any] = {}
    try:
        for f in frames:
            scene.frame_set(f)
            try:
                results[f] = measure()
            except ValueError as exc:
                raise ValueError(f"F{f}: {exc}") from exc
    finally:
        scene.frame_set(current, subframe=subframe)
    return results


def _range_label(frames: list[int]) -> str:
    return f"F{frames[0]}..{frames[-1]} ({len(frames)}f)"


def _world_points(context: bpy.types.Context, obj: bpy.types.Object) -> np.ndarray:
    matrix = np.array(obj.evaluated_get(context.evaluated_depsgraph_get()).matrix_world)
    positions = _evaluated(obj) @ matrix[:3, :3].T + matrix[:3, 3]
    if positions.shape[:2] != (len(obj.data.curves), obj["c2s_steps"]):
        raise ValueError("Strand topology changed. Regenerate the hair.")
    return positions


def _crossing_score(row: tuple[int, ...]) -> tuple[int, int]:
    # After segment three is a subset of main. Use it only to break ties.
    return row[0] + sum(row[2:]), row[1]
