"""Blender Operators for Card2Strand Hair Generator."""
from __future__ import annotations

import bpy

from .blender_ops import (
    build_principled_hair_material,
    create_hair_curves_object,
    estimate_head_center_world,
    export_curves_to_alembic,
    extract_hair_mesh_world,
    extract_simple_mesh_world,
)
from .core import (
    GenerationConfig,
    classify_hair_islands,
    extract_blender_image_linear_rgb,
    find_material_diffuse_image,
    generate_strands_from_card_meshes,
)


def _resolve_source_mesh(context: bpy.types.Context, settings) -> bpy.types.Object | None:
    if settings.source_mesh is not None and settings.source_mesh.type == "MESH":
        return settings.source_mesh
    active = context.active_object
    if active is not None and active.type == "MESH":
        return active
    return None


def _resolve_curves_obj(context: bpy.types.Context, settings) -> bpy.types.Object | None:
    if settings.export_curves_obj is not None and settings.export_curves_obj.type == "CURVES":
        return settings.export_curves_obj
    active = context.active_object
    if active is not None and active.type == "CURVES":
        return active
    return None


def _extract_and_classify(context: bpy.types.Context, settings):
    source_obj = _resolve_source_mesh(context, settings)
    if source_obj is None:
        raise ValueError("Select a MESH object or assign 'Hair Cards Mesh' first.")

    hair_data = extract_hair_mesh_world(
        source_obj,
        uv_layer_name=settings.uv_layer_name,
        use_evaluated=settings.use_evaluated_mesh,
    )
    scalp_data = extract_simple_mesh_world(
        settings.scalp_mesh,
        use_evaluated=settings.use_evaluated_mesh,
    )
    collider_data = extract_simple_mesh_world(
        settings.collider_mesh,
        use_evaluated=settings.use_evaluated_mesh,
    )
    head_center = estimate_head_center_world(
        hair_data["vertices"],
        scalp_mesh=scalp_data,
        collider_mesh=collider_data,
        head_center_obj=settings.head_center_obj,
    )

    cards, topo_report = classify_hair_islands(
        hair_data["vertices"],
        hair_data["faces"],
        hair_data["uvs"],
        hair_data["normals"],
        hair_data["mat_indices"],
        head_center,
        deduplicate_inner_shells=settings.deduplicate_inner_shells,
        skip_crown_cap=settings.skip_crown_cap,
        min_tris=settings.min_island_tris,
        min_length_m=settings.min_lock_length_mm * 1e-3,
        seam_shared_verts_threshold=settings.seam_shared_verts,
        outward_dot_threshold=settings.outward_dot_threshold,
    )
    return source_obj, cards, topo_report, scalp_data, collider_data, head_center


class CARD2STRAND_OT_analyze_cards(bpy.types.Operator):
    """Inspect hair-card UV islands, outer/inner shell pairing, and sculpted thickness"""

    bl_idname = "card2strand.analyze_cards"
    bl_label = "Analyze Hair Cards"
    bl_options = {"REGISTER"}

    def execute(self, context: bpy.types.Context):
        settings = context.scene.card2strand
        try:
            source_obj, cards, topo, _, _, _ = _extract_and_classify(context, settings)
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}

        thick_str = (
            f"{topo['median_thickness_mm']:.2f} mm ({topo['paired_thickness_count']} paired)"
            if topo["median_thickness_mm"] is not None
            else "N/A (single-sided)"
        )
        summary = (
            f"{source_obj.name}: {topo['total_islands']} islands -> "
            f"{topo['outer_cards']} outer cards, {topo['inner_shells_skipped']} inner skipped | "
            f"thickness: {thick_str}"
        )
        settings.last_status = summary
        self.report({"INFO"}, summary)
        return {"FINISHED"}


class CARD2STRAND_OT_generate(bpy.types.Operator):
    """Generate volumetric 3D hair curves from hair-card mesh islands"""

    bl_idname = "card2strand.generate"
    bl_label = "Generate Volumetric Strands"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context):
        settings = context.scene.card2strand
        try:
            source_obj, cards, topo, scalp_data, collider_data, head_center = _extract_and_classify(
                context, settings
            )
            if not cards:
                raise ValueError(
                    f"No valid outer hair cards detected ({topo['total_islands']} raw islands). "
                    "Lower 'Min Island Tris' / 'Min Lock Length' or disable 'Deduplicate Inner Shells'."
                )

            tex_rgb = None
            if settings.sample_uv_colors:
                img = settings.texture_override or find_material_diffuse_image(source_obj)
                if img is not None:
                    tex_rgb = extract_blender_image_linear_rgb(img)

            cfg = GenerationConfig(
                n_strands=settings.n_strands,
                points_per_strand=settings.points_per_strand,
                seed=settings.seed,
                ignore_uv=settings.ignore_uv,
                clump_strength=settings.clump_strength,
                noise_amp_mm=settings.noise_amp_mm,
                flyaway_ratio=settings.flyaway_ratio,
                thickness_scale=settings.thickness_scale,
                root_radius_mm=settings.root_radius_mm,
                tip_radius_ratio=settings.tip_radius_ratio,
                snap_roots_to_scalp=settings.snap_roots_to_scalp,
                max_root_snap_mm=settings.max_root_snap_mm,
                collider_clearance_mm=settings.collider_clearance_mm,
                sample_uv_colors=settings.sample_uv_colors,
            )

            res = generate_strands_from_card_meshes(
                cards,
                head_center=head_center,
                config=cfg,
                scalp_mesh=scalp_data,
                collider_mesh=collider_data,
                texture_linear_rgb=tex_rgb,
                texture_origin_bottom_left=True,
            )

            mat = None
            if settings.create_material:
                mat = build_principled_hair_material(
                    name=f"M_{settings.output_name}",
                    use_hair_color_attr=bool(res.get("strand_colors") is not None),
                    base_color=tuple(settings.fallback_base_color),
                    roughness=settings.mat_roughness,
                    radial_roughness=settings.mat_radial_roughness,
                    coat=settings.mat_coat,
                    root_darkening=settings.mat_root_darkening,
                    backlit_translucency=settings.mat_backlit_translucency,
                    replace_existing=settings.replace_existing,
                )

            target_col = source_obj.users_collection[0] if source_obj.users_collection else context.collection
            curves_obj = create_hair_curves_object(
                name=settings.output_name.strip() or "HairStrands_18k",
                result=res,
                collection=target_col,
                replace_existing=settings.replace_existing,
                surface_object=settings.scalp_mesh,
                material=mat,
            )
            settings.export_curves_obj = curves_obj

            if settings.hide_source_hair:
                source_obj.hide_viewport = True
                source_obj.hide_render = True

            # Select the newly created curves object
            for o in context.selected_objects:
                o.select_set(False)
            curves_obj.select_set(True)
            context.view_layer.objects.active = curves_obj

        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}

        st = res["stats"]
        modes = ", ".join(f"{k}:{v}" for k, v in sorted(st["param_mode_counts"].items()))
        summary = (
            f"Generated {st['n_strands']:,}x{st['m_points']} strands from {st['cards_count']} cards "
            f"({modes}) in {st['elapsed_sec']:.2f}s | "
            f"UV color: {'ON' if st['sampled_uv_colors'] else 'OFF'} | "
            f"snapped: {st['snapped_roots']} | pushed: {st['collider_pushed_pts']}"
        )
        settings.last_status = summary
        self.report({"INFO"}, summary)
        return {"FINISHED"}


class CARD2STRAND_OT_build_material(bpy.types.Operator):
    """Build or update the Principled Hair BSDF material on the target CURVES object"""

    bl_idname = "card2strand.build_material"
    bl_label = "Build / Update Hair Material"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context):
        settings = context.scene.card2strand
        curves_obj = _resolve_curves_obj(context, settings)
        if curves_obj is None:
            self.report({"ERROR"}, "Select a CURVES object or generate hair strands first.")
            return {"CANCELLED"}

        has_color = "hair_color" in curves_obj.data.attributes
        mat = build_principled_hair_material(
            name=f"M_{curves_obj.name}",
            use_hair_color_attr=has_color,
            base_color=tuple(settings.fallback_base_color),
            roughness=settings.mat_roughness,
            radial_roughness=settings.mat_radial_roughness,
            coat=settings.mat_coat,
            root_darkening=settings.mat_root_darkening,
            backlit_translucency=settings.mat_backlit_translucency,
            replace_existing=True,
        )
        curves_obj.data.materials.clear()
        curves_obj.data.materials.append(mat)

        msg = f"Assigned material '{mat.name}' to '{curves_obj.name}' (hair_color={'ON' if has_color else 'OFF'})"
        settings.last_status = msg
        self.report({"INFO"}, msg)
        return {"FINISHED"}


class CARD2STRAND_OT_export_alembic(bpy.types.Operator):
    """Export target CURVES object to Alembic (.abc) with Blender 5.3 AnimTimeTag support"""

    bl_idname = "card2strand.export_alembic"
    bl_label = "Export Curves to Alembic (.abc)"
    bl_options = {"REGISTER"}

    def execute(self, context: bpy.types.Context):
        settings = context.scene.card2strand
        curves_obj = _resolve_curves_obj(context, settings)
        if curves_obj is None:
            self.report({"ERROR"}, "Select a CURVES object or assign 'Curves Object' first.")
            return {"CANCELLED"}

        if not settings.alembic_filepath.strip():
            self.report({"ERROR"}, "Specify a valid Alembic (.abc) output path.")
            return {"CANCELLED"}

        if settings.alembic_use_scene_range:
            f_start = context.scene.frame_start
            f_end = context.scene.frame_end
        else:
            f_start = settings.alembic_frame_start
            f_end = settings.alembic_frame_end

        try:
            rep = export_curves_to_alembic(
                curves_obj,
                settings.alembic_filepath,
                frame_start=f_start,
                frame_end=f_end,
                use_anim_time_tag=settings.alembic_anim_time_tag,
                verify_roundtrip=settings.alembic_verify,
            )
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}

        size_mb = rep["size_bytes"] / (1024.0 * 1024.0)
        v_str = ""
        if "verify" in rep:
            v = rep["verify"]
            v_str = (
                f" | verified {v['imported_curves']:,} curves, "
                f"radius={'OK' if v['has_radius'] else 'MISSING'}, "
                f"err={v['max_pos_err_m']} m"
            )
        msg = f"Exported {rep['filepath']} ({size_mb:.2f} MB, f{f_start}-{f_end}){v_str}"
        settings.last_status = msg
        self.report({"INFO"}, msg)
        return {"FINISHED"}


CLASSES = (
    CARD2STRAND_OT_analyze_cards,
    CARD2STRAND_OT_generate,
    CARD2STRAND_OT_build_material,
    CARD2STRAND_OT_export_alembic,
)
