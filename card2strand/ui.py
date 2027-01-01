"""3D Viewport N-Panel UI for Card2Strand Hair Generator."""
from __future__ import annotations

from typing import Any

import bpy


def _foldout_icon(expanded: bool) -> str:
    return "TRIA_DOWN" if expanded else "TRIA_RIGHT"


def _draw_prop_search_or_prop(
    col: Any,
    settings: Any,
    prop_name: str,
    source_mesh: Any,
    collection_name: str,
) -> None:
    if source_mesh:
        col.prop_search(settings, prop_name, source_mesh.data, collection_name)
    else:
        col.prop(settings, prop_name)


def _draw_pipeline_and_inputs(layout: Any, settings: Any, live: bool) -> None:
    layout.row(align=True).prop(settings, "pipeline", expand=True)
    if live:
        layout.label(text="Surface Follow  /  Cycles", icon="GEOMETRY_NODES")
    # 1. Input Objects
    box = layout.box()
    box.label(text="Input Meshes", icon="OUTLINER_OB_MESH")
    col = box.column(align=True)
    col.prop(settings, "source_mesh")
    if not live:
        col.prop(settings, "scalp_mesh")
        col.prop(settings, "collider_mesh")
    col.prop(settings, "head_center_obj")
    if not live:
        col.prop(settings, "use_evaluated_mesh")
    _draw_prop_search_or_prop(col, settings, "uv_layer_name", settings.source_mesh, "uv_layers")
    if live:
        col.prop(settings, "flow_axis")
        if settings.flow_axis == "FIELD":
            _draw_prop_search_or_prop(col, settings, "flow_attribute", settings.source_mesh, "attributes")
        col.prop(settings, "reverse_flow")
        col.label(text="Bind in a rest pose", icon="INFO")


def _draw_topology_foldout(layout: Any, settings: Any, live: bool) -> None:
    # 2. Topology & Shell Filter
    box = layout.box()
    row = box.row()
    row.prop(
        settings,
        "show_topology_panel",
        icon=_foldout_icon(bool(settings.show_topology_panel)),
        emboss=False,
    )
    if settings.show_topology_panel:
        col = box.column(align=True)
        if live:
            col.prop(settings, "smart_filter")
            if settings.smart_filter:
                col.prop(settings, "low_root_cut")
        col.prop(settings, "deduplicate_inner_shells")
        col.prop(settings, "skip_crown_cap")
        col.prop(settings, "min_island_tris")
        col.prop(settings, "min_lock_length_mm")
        if settings.deduplicate_inner_shells:
            col.prop(settings, "seam_shared_verts")
            col.prop(settings, "outward_dot_threshold")
    box.operator("card2strand.analyze_cards", icon="VIEWZOOM")


def _draw_next_gen_styling(box: Any, settings: Any) -> None:
    box.prop(
        settings,
        "show_regions_panel",
        icon=_foldout_icon(bool(settings.show_regions_panel)),
        emboss=False,
    )
    if settings.show_regions_panel:
        col = box.column(align=True)
        col.prop(settings, "head_radius_mm")
        col.prop(settings, "region_density")
        if settings.region_density:
            for key in (
                "density_front",
                "density_side",
                "density_back",
                "density_accent",
                "accent_threshold",
            ):
                col.prop(settings, key)
        col.prop(settings, "generate_crown")
        if settings.generate_crown:
            for key in ("crown_ratio", "crown_part", "crown_loft", "crown_guard"):
                col.prop(settings, key)
    col = box.column(align=True)
    col.prop(settings, "bundle_size")
    col.prop(settings, "sweep")
    col.prop(settings, "spread")
    box.prop(
        settings,
        "show_volume_panel",
        icon=_foldout_icon(bool(settings.show_volume_panel)),
        emboss=False,
    )
    if settings.show_volume_panel:
        col = box.column(align=True)
        for key in (
            "volume_clump",
            "stagger",
            "contrast",
            "radius_scale",
            "max_shift_mm",
            "wisp_fraction",
            "undercoat",
            "flyaway_scale",
            "fringe_layers",
        ):
            col.prop(settings, key)
        if settings.fringe_layers:
            col.prop(settings, "fringe_width_mm")
            col.prop(settings, "fringe_front_mm")
            col.prop(settings, "fringe_height_mm")


def _draw_classic_section(col: Any, settings: Any) -> None:
    col.prop(settings, "ignore_uv")
    col.prop(settings, "clump_strength")
    col.prop(settings, "noise_amp_mm")
    col.prop(settings, "flyaway_ratio")
    col.prop(settings, "thickness_scale")
    col.prop(settings, "snap_roots_to_scalp")
    if settings.snap_roots_to_scalp:
        col.prop(settings, "max_root_snap_mm")
    col.prop(settings, "collider_clearance_mm")


def _draw_volumetric_box(layout: Any, settings: Any, live: bool) -> None:
    # 3. Volumetric Strand Generation
    box = layout.box()
    box.label(text="Volumetric Strands", icon="CURVES_DATA")
    if live:
        row = box.row(align=True)
        row.operator("card2strand.density", text="Preview 5k").final = False
        row.operator("card2strand.density", text="Final 50k").final = True
    col = box.column(align=True)
    col.prop(settings, "n_strands")
    col.prop(settings, "points_per_strand")
    col.prop(settings, "seed")
    if live:
        _draw_next_gen_styling(box, settings)
    else:
        _draw_classic_section(col, settings)

    col = box.column(align=True)
    col.prop(settings, "root_radius_mm")
    col.prop(settings, "tip_radius_ratio")


def _draw_crown_and_long_hair(layout: Any, settings: Any) -> None:
    box = layout.box()
    box.label(text="Crown & Long Hair", icon="CURVES_DATA")
    col = box.column(align=True)
    if settings.generate_crown:
        col.prop(settings, "crown_blend")
        col.prop(settings, "crown_softness")
        col.prop(settings, "temple_sweep")
        col.prop(settings, "crown_color_match")
        col.prop(settings, "crown_part_depth")
    for key in ("tail_gather", "tail_fullness", "tail_curl", "rear_fill", "braid_mode"):
        col.prop(settings, key)
    if settings.braid_mode != "OFF":
        col.prop(settings, "braid_bind_mode")
        if settings.braid_mode == "CURVE":
            col.prop(settings, "braid_object")
        else:
            col.prop(settings, "braid_outset")
        for key in (
            "braid_width",
            "braid_pitch",
            "braid_variation",
            "braid_taper_stagger",
            "braid_strands",
        ):
            col.prop(settings, key)


def _draw_next_gen_guides(layout: Any, settings: Any) -> None:
    box = layout.box()
    box.label(text="Guides & Bind Clearance", icon="CURVE_DATA")
    col = box.column(align=True)
    col.prop(settings, "guide_mode")
    if settings.guide_mode == "CURVE":
        col.prop(settings, "guide_object")
        col.prop(settings, "guide_radius_mm")
    if settings.guide_mode != "OFF":
        col.prop(settings, "guide_strength")
    if settings.export_curves_obj:
        col.operator("card2strand.create_guides")
    col.prop(settings, "collider_mesh")
    col.prop(settings, "collision_collection")
    if settings.collision_collection:
        col.prop(settings, "collision_ceiling")
        col.prop(settings, "shoulder_drape")
    if settings.collider_mesh or settings.collision_collection:
        col.prop(settings, "collider_clearance_mm")
        col.prop(settings, "live_collision")
        if settings.live_collision:
            col.prop(settings, "live_collision_viewport")
            col.label(text="Live GN collision • no Python handlers")
        else:
            col.label(text="Bind pose only • regenerate after edits")


def _draw_shading_foldout(layout: Any, settings: Any, live: bool) -> None:
    # 4. Color & Shading
    box = layout.box()
    row = box.row()
    row.prop(
        settings,
        "show_shading_panel",
        icon=_foldout_icon(bool(settings.show_shading_panel)),
        emboss=False,
    )
    if settings.show_shading_panel:
        col = box.column(align=True)
        col.prop(settings, "sample_uv_colors")
        if settings.sample_uv_colors:
            col.prop(settings, "texture_override")
        col.prop(settings, "create_material")
        if settings.create_material:
            col.prop(settings, "fallback_base_color")
            col.prop(settings, "mat_roughness")
            col.prop(settings, "mat_radial_roughness")
            col.prop(settings, "mat_coat")
            if live:
                col.prop(settings, "color_calibration")
                col.prop(settings, "color_ev")
                col.prop(settings, "color_saturation")
                col.prop(settings, "window_strength")
                if settings.window_strength > 0:
                    col.prop(settings, "window_light_obj")
            col.prop(settings, "mat_root_darkening")
            col.prop(settings, "mat_backlit_translucency")
        box.operator("card2strand.build_material", icon="MATERIAL")


def _draw_generation_actions(layout: Any, context: bpy.types.Context, settings: Any, live: bool) -> None:
    # 5. Output & Primary Generate Action
    box = layout.box()
    col = box.column(align=True)
    col.prop(settings, "output_name")
    row = col.row(align=True)
    row.prop(settings, "replace_existing")
    row.prop(settings, "hide_source_hair")

    gen_row = box.row()
    gen_row.scale_y = 1.4
    gen_row.enabled = context.mode == "OBJECT"
    gen_row.operator(
        "card2strand.generate",
        text="Generate & Bind" if live else "Generate Static Hair",
        icon="OUTLINER_OB_CURVES",
    )
    if context.mode != "OBJECT":
        box.label(text="Switch to Object Mode", icon="INFO")
    if live:
        box.prop(settings, "export_curves_obj", text="Result")
        box.prop(settings, "audit_frame_range")
        if settings.audit_frame_range:
            box.prop(settings, "audit_samples")
        box.operator("card2strand.audit", icon="CHECKMARK")
        if settings.collider_mesh or settings.collision_collection:
            box.operator("card2strand.intersections", icon="VIEWZOOM")


def _draw_alembic_foldout(layout: Any, settings: Any, live: bool) -> None:
    # 6. Alembic Export
    box = layout.box()
    row = box.row()
    row.prop(
        settings,
        "show_alembic_panel",
        icon=_foldout_icon(bool(settings.show_alembic_panel)),
        emboss=False,
    )
    if settings.show_alembic_panel:
        col = box.column(align=True)
        if not live:
            col.prop(settings, "export_curves_obj")
        col.prop(settings, "alembic_filepath")
        col.prop(settings, "alembic_use_scene_range")
        if not settings.alembic_use_scene_range:
            row = col.row(align=True)
            row.prop(settings, "alembic_frame_start")
            row.prop(settings, "alembic_frame_end")
        col.prop(settings, "alembic_anim_time_tag")
        col.prop(settings, "alembic_verify")
        box.operator("card2strand.export_alembic", icon="EXPORT")


def _draw_status_box(layout: Any, settings: Any) -> None:
    # 7. Last Run Summary
    if settings.last_status:
        box = layout.box()
        box.label(text="Last Status", icon="INFO")
        for chunk in _wrap_status(settings.last_status, 42):
            box.label(text=chunk)


class CARD2STRAND_PT_main(bpy.types.Panel):
    bl_label = "Card2Strand Hair"
    bl_idname = "CARD2STRAND_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Card2Strand"

    def draw(self, context: bpy.types.Context) -> None:
        layout = self.layout
        settings = context.scene.card2strand
        live = settings.pipeline == "NEXT_GEN"

        _draw_pipeline_and_inputs(layout, settings, live)
        _draw_topology_foldout(layout, settings, live)
        _draw_volumetric_box(layout, settings, live)
        if live:
            _draw_crown_and_long_hair(layout, settings)
            _draw_next_gen_guides(layout, settings)
        _draw_shading_foldout(layout, settings, live)
        _draw_generation_actions(layout, context, settings, live)
        _draw_alembic_foldout(layout, settings, live)
        _draw_status_box(layout, settings)


def _wrap_status(text: str, width: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    cur = ""
    for w in words:
        if cur and len(cur) + 1 + len(w) > width:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}" if cur else w
    if cur:
        lines.append(cur)
    return lines


CLASSES = (CARD2STRAND_PT_main,)
