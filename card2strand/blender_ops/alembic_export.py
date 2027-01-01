"""Static & animated Alembic (.abc) exporter for Blender CURVES.

Includes the Blender 5.3 `AnimTimeTag` fix: Blender's native Alembic exporter
silently skips frames 2..N on `CURVES` objects unless the depsgraph detects a
time-dependent modifier. Attaching a temporary zero-offset Geometry Nodes
modifier driven by `SceneTime.Seconds * 0.0 -> SetPosition.Offset` forces clean
per-frame sampling with 0.0000000 m numerical drift, and is cleaned up right
after export.
"""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import bpy
import numpy as np

from .surface_follow import _set_input


@contextmanager
def _render_collision_preview(obj: bpy.types.Object) -> Iterator[None]:
    """Match the RENDER export when verification reads the viewport depsgraph."""
    mod = obj.modifiers.get("Hair • Surface Follow")
    if not obj.get("c2s_live_col_socket") or not mod or not mod.node_group:
        yield
        return
    socket = mod.node_group.interface.items_tree.get("Viewport Collision")
    if not socket:
        yield
        return
    key = socket.identifier
    enabled = (getattr(mod.properties.inputs, key).value
               if hasattr(mod, "properties") and hasattr(mod.properties, "inputs") else mod[key])
    if enabled:
        yield
        return
    try:
        _set_input(mod, key, True)
        obj.data.update_tag()
        yield
    finally:
        _set_input(mod, key, False)
        obj.data.update_tag()


def _attach_anim_time_tag(obj: bpy.types.Object) -> tuple[bpy.types.Modifier, bpy.types.NodeTree]:
    mod = obj.modifiers.new("C2S_AnimTimeTag", "NODES")
    ng = bpy.data.node_groups.new("C2S_AnimTimeTagNG", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")

    ni = ng.nodes.new("NodeGroupInput")
    no = ng.nodes.new("NodeGroupOutput")
    sp = ng.nodes.new("GeometryNodeSetPosition")
    st = ng.nodes.new("GeometryNodeInputSceneTime")
    comb = ng.nodes.new("ShaderNodeCombineXYZ")
    mul = ng.nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    mul.inputs[1].default_value = 0.0

    ng.links.new(ni.outputs["Geometry"], sp.inputs["Geometry"])
    ng.links.new(st.outputs["Seconds"], mul.inputs[0])
    ng.links.new(mul.outputs["Value"], comb.inputs["X"])
    ng.links.new(comb.outputs["Vector"], sp.inputs["Offset"])
    ng.links.new(sp.outputs["Geometry"], no.inputs["Geometry"])
    mod.node_group = ng
    return mod, ng


def export_curves_to_alembic(
    curves_obj: bpy.types.Object,
    filepath: str | Path,
    *,
    frame_start: int = 1,
    frame_end: int = 1,
    use_anim_time_tag: bool = True,
    verify_roundtrip: bool = False,
) -> dict[str, Any]:
    """Export a Blender `CURVES` object to Alembic `.abc` and optionally verify round-trip."""
    if curves_obj is None or curves_obj.type != "CURVES":
        raise ValueError("Selected export target must be a Blender CURVES object.")

    abc_path = Path(bpy.path.abspath(str(filepath))).resolve()
    abc_path.parent.mkdir(parents=True, exist_ok=True)

    f_start = int(frame_start)
    f_end = max(f_start, int(frame_end))
    is_animated = f_end > f_start

    # Preserve selection state cleanly
    view_layer = bpy.context.view_layer
    prev_active = view_layer.objects.active
    prev_selected = [o for o in bpy.context.scene.objects if o.select_get()]

    scene = bpy.context.scene
    current, subframe = scene.frame_current, scene.frame_subframe
    temp_mod = None
    temp_ng = None
    try:
        for o in prev_selected:
            o.select_set(False)
        curves_obj.select_set(True)
        view_layer.objects.active = curves_obj

        if is_animated and use_anim_time_tag:
            temp_mod, temp_ng = _attach_anim_time_tag(curves_obj)

        result = bpy.ops.wm.alembic_export(
            filepath=str(abc_path),
            start=f_start,
            end=f_end,
            selected=True,
            flatten=False,
            uvs=False,
            normals=False,
            vcolors=False,
            curves_as_mesh=False,
            export_hair=True,
            as_background_job=False,
            evaluation_mode="RENDER",
        )
        if result != {"FINISHED"}:
            raise RuntimeError("Alembic export was cancelled.")
        verified = None
        if verify_roundtrip:
            with _render_collision_preview(curves_obj):
                verified = _verify_alembic_curves_in_scene(abc_path, curves_obj, f_start, f_end)
    finally:
        if temp_mod is not None and temp_mod.name in curves_obj.modifiers:
            curves_obj.modifiers.remove(temp_mod)
        if temp_ng is not None and temp_ng.users == 0:
            bpy.data.node_groups.remove(temp_ng)

        scene.frame_set(current, subframe=subframe)
        for o in bpy.context.selected_objects:
            o.select_set(False)
        for o in prev_selected:
            if o.name in bpy.data.objects:
                o.select_set(True)
        if prev_active is not None and prev_active.name in bpy.data.objects:
            view_layer.objects.active = prev_active

    report: dict[str, Any] = {
        "filepath": str(abc_path),
        "size_bytes": int(abc_path.stat().st_size),
        "frame_start": f_start,
        "frame_end": f_end,
        "used_anim_time_tag": bool(is_animated and use_anim_time_tag),
        "source_curves": len(curves_obj.data.curves),
        "source_points": len(curves_obj.data.points),
    }

    if verified is not None:
        report["verify"] = verified

    return report


def _verify_alembic_curves_in_scene(
    abc_path: Path,
    source_obj: bpy.types.Object,
    start: int,
    end: int,
) -> dict[str, Any]:
    """Import exported Alembic temporarily into current scene, compare point error, and clean up."""
    before_names = set(bpy.data.objects.keys())
    before_cache_names = set(bpy.data.cache_files.keys())

    bpy.ops.wm.alembic_import(filepath=str(abc_path), as_background_job=False, set_frame_range=False)
    new_objs = [
        bpy.data.objects[n]
        for n in bpy.data.objects.keys()  # noqa: SIM118 - Blender bpy_prop_collection keys() yields names
        if n not in before_names
    ]
    imp_curves = [o for o in new_objs if o.type == "CURVES"]

    try:
        if not imp_curves:
            raise RuntimeError("Alembic verification failed: imported archive contains no CURVES object.")
        imp_obj = imp_curves[0]
        frames = sorted({start, (start + end) // 2, end})
        maximum = 0.
        for frame in frames:
            bpy.context.scene.frame_set(frame)
            depsgraph = bpy.context.evaluated_depsgraph_get()
            ev_imp = imp_obj.evaluated_get(depsgraph).data
            ev_src = source_obj.evaluated_get(depsgraph).data
            count = len(ev_src.points)
            if (not count or len(ev_imp.points) != count or len(ev_imp.curves) != len(ev_src.curves)
                    or "radius" not in ev_imp.attributes):
                raise RuntimeError(f"Alembic topology or radius mismatch at frame {frame}.")
            p_imp = np.empty(count * 3, dtype=np.float32)
            p_src = np.empty_like(p_imp)
            ev_imp.attributes["position"].data.foreach_get("vector", p_imp)
            ev_src.attributes["position"].data.foreach_get("vector", p_src)
            error = float(np.max(np.abs(p_imp - p_src)))
            if not np.isfinite(error) or error > 1.e-5:
                raise RuntimeError(f"Alembic position error at frame {frame}: {error:.7f} m.")
            maximum = max(maximum, error)
        return {
            "imported_curves": len(ev_imp.curves),
            "imported_points": count,
            "has_radius": True,
            "checked_frames": frames,
            "max_pos_err_m": round(maximum, 7),
        }
    finally:
        orphan_ids = []
        for obj in new_objs:
            data = obj.data
            bpy.data.objects.remove(obj, do_unlink=True)
            if data is not None and data.users == 0:
                orphan_ids.append(data)
        for cname in list(bpy.data.cache_files.keys()):
            if cname not in before_cache_names:
                cf = bpy.data.cache_files[cname]
                if cf.users == 0:
                    orphan_ids.append(cf)
        if orphan_ids:
            bpy.data.batch_remove(ids=orphan_ids)
