"""3D Viewport N-Panel UI for Card2Strand Hair Generator."""
from __future__ import annotations

import bpy


class CARD2STRAND_PT_main(bpy.types.Panel):
    bl_label = "Card2Strand Hair"
    bl_idname = "CARD2STRAND_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Card2Strand"

    def draw(self, context: bpy.types.Context):
        layout = self.layout
        settings = context.scene.card2strand

        # 1. Input Objects
        box = layout.box()
        box.label(text="Input Meshes", icon="OUTLINER_OB_MESH")
        col = box.column(align=True)
        col.prop(settings, "source_mesh")
        col.prop(settings, "scalp_mesh")
        col.prop(settings, "collider_mesh")
        col.prop(settings, "head_center_obj")
        row = box.row(align=True)
        row.prop(settings, "use_evaluated_mesh")
        box.prop(settings, "uv_layer_name")

        # 2. Topology & Shell Filter
        box = layout.box()
        row = box.row()
        row.prop(
            settings,
            "show_topology_panel",
            icon="TRIA_DOWN" if settings.show_topology_panel else "TRIA_RIGHT",
            emboss=False,
        )
        if settings.show_topology_panel:
            col = box.column(align=True)
            col.prop(settings, "deduplicate_inner_shells")
            col.prop(settings, "skip_crown_cap")
            col.prop(settings, "min_island_tris")
            col.prop(settings, "min_lock_length_mm")
            if settings.deduplicate_inner_shells:
                col.prop(settings, "seam_shared_verts")
                col.prop(settings, "outward_dot_threshold")
            box.operator("card2strand.analyze_cards", icon="VIEWZOOM")

        # 3. Volumetric Strand Generation
        box = layout.box()
        box.label(text="Volumetric Strands", icon="CURVES_DATA")
        col = box.column(align=True)
        col.prop(settings, "n_strands")
        col.prop(settings, "points_per_strand")
        col.prop(settings, "seed")
        col.prop(settings, "ignore_uv")

        col = box.column(align=True)
        col.prop(settings, "clump_strength")
        col.prop(settings, "noise_amp_mm")
        col.prop(settings, "flyaway_ratio")
        col.prop(settings, "thickness_scale")

        col = box.column(align=True)
        col.prop(settings, "root_radius_mm")
        col.prop(settings, "tip_radius_ratio")

        col = box.column(align=True)
        col.prop(settings, "snap_roots_to_scalp")
        if settings.snap_roots_to_scalp:
            col.prop(settings, "max_root_snap_mm")
        col.prop(settings, "collider_clearance_mm")

        # 4. Color & Shading
        box = layout.box()
        row = box.row()
        row.prop(
            settings,
            "show_shading_panel",
            icon="TRIA_DOWN" if settings.show_shading_panel else "TRIA_RIGHT",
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
                col.prop(settings, "mat_root_darkening")
                col.prop(settings, "mat_backlit_translucency")
            box.operator("card2strand.build_material", icon="MATERIAL")

        # 5. Output & Primary Generate Action
        box = layout.box()
        col = box.column(align=True)
        col.prop(settings, "output_name")
        row = col.row(align=True)
        row.prop(settings, "replace_existing")
        row.prop(settings, "hide_source_hair")

        gen_row = box.row()
        gen_row.scale_y = 1.4
        gen_row.operator("card2strand.generate", icon="OUTLINER_OB_CURVES")

        # 6. Alembic Export
        box = layout.box()
        row = box.row()
        row.prop(
            settings,
            "show_alembic_panel",
            icon="TRIA_DOWN" if settings.show_alembic_panel else "TRIA_RIGHT",
            emboss=False,
        )
        if settings.show_alembic_panel:
            col = box.column(align=True)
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

        # 7. Last Run Summary
        if settings.last_status:
            box = layout.box()
            box.label(text="Last Status", icon="INFO")
            for chunk in _wrap_status(settings.last_status, 42):
                box.label(text=chunk)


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
