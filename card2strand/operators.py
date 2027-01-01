"""Blender Operators for Card2Strand Hair Generator."""
from __future__ import annotations

from collections import Counter

import bpy
import numpy as np
from mathutils import Vector

from .blender_ops import (
    build_principled_hair_material,
    create_hair_curves_object,
    estimate_head_center_world,
    export_curves_to_alembic,
    extract_hair_mesh_world,
    extract_simple_mesh_world,
)
from .blender_ops.curves_builder import previous_output, remove_output, braid_of
from .blender_ops.live_groom import audit_live, generate_live, _evaluated, _read
from .blender_ops.guide_curves import editable_guides
from .blender_ops.clearance import intersection_counts, intersection_report
from .core.regions import estimate_origin, head_layout
from .core.pigment import calibrate
from .core import (
    GenerationConfig,
    classify_hair_islands,
    extract_blender_image_linear_rgb,
    find_material_diffuse_image,
    find_material_diffuse_images,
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
        layout = head_layout(cards, radius=settings.head_radius_mm * .001,
                             smart=settings.smart_filter, clean_shells=settings.deduplicate_inner_shells,
                             low_cut=settings.low_root_cut, partition_cap=settings.generate_crown)
    return source_obj, cards, topo_report, scalp_data, collider_data, head_center, layout, rotation


class CARD2STRAND_OT_analyze_cards(bpy.types.Operator):
    """Inspect hair-card UV islands, outer/inner shell pairing, and sculpted thickness"""

    bl_idname = "card2strand.analyze_cards"
    bl_label = "Analyze Hair Cards"
    bl_options = {"REGISTER"}

    def execute(self, context: bpy.types.Context):
        settings = context.scene.card2strand
        try:
            source_obj, cards, topo, _, _, _, layout, _ = _extract_and_classify(context, settings)
        except Exception as exc:
            settings.last_status = str(exc)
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
        if layout:
            excluded = Counter(layout.excluded.values())
            summary += (f" | {len(layout.main)} main, {len(layout.cap)} cap, "
                        f"{excluded['inward']} inward, {excluded['low']} low, "
                        f"{excluded['fragment']} fragments | "
                        f"{'full head' if layout.full_head else 'partial groom'}")
        settings.last_status = summary
        self.report({"INFO"}, summary)
        return {"FINISHED"}


def _material(obj, settings):
    base = tuple(settings.fallback_base_color)
    attribute = "hair_color"
    pigment = strength = 0.
    if obj.get("c2s_socket"):
        strength = settings.color_calibration
        args = strength, settings.color_ev, settings.color_saturation
        attrs = obj.data.attributes
        if attribute in attrs and args != (0., 0., 1.):
            rgba = np.empty((len(obj.data.points), 4), np.float32)
            attrs[attribute].data.foreach_get("color", rgba.ravel())
            regions = _read(obj.data, "hair_region") if "hair_region" in attrs else None
            rgba[:, :3], pigment = calibrate(rgba[:, :3], *args, regions=regions)
            attribute = "hair_albedo"
            out = attrs.get(attribute) or attrs.new(attribute, "FLOAT_COLOR", "POINT")
            out.data.foreach_set("color", rgba.ravel())
            obj.data.update_tag()
        elif attribute not in attrs:
            base, pigment = calibrate(base, *args)
    window_light_dir = (-0.28, -0.743, 0.603)
    ref = settings.window_light_obj
    if ref is not None:
        if ref.type == "LIGHT" and getattr(ref.data, "type", "") in {"SUN", "AREA", "SPOT"}:
            v = ref.matrix_world.to_3x3() @ Vector((0., 0., 1.))
        else:
            origin = (settings.head_center_obj or obj).matrix_world.translation
            v = ref.matrix_world.translation - origin
        if v.length > 1.e-6:
            window_light_dir = tuple(v.normalized())
    mat = build_principled_hair_material(
        name=f"M_{obj.name}",
        use_hair_color_attr="hair_color" in obj.data.attributes,
        base_color=base, color_attribute=attribute,
        calibration=strength, pigment=pigment,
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


class CARD2STRAND_OT_guides(bpy.types.Operator):
    """Create editable guides from the live groom. Edit the curves, then generate again"""
    bl_idname = "card2strand.create_guides"
    bl_label = "Create Editable Guides"
    bl_options = {"UNDO"}

    def execute(self, context):
        settings = context.scene.card2strand
        obj = _resolve_curves_obj(context, settings)
        try:
            audit_live(obj)
            n = obj["c2s_main"]
            guides = editable_guides(obj, _evaluated(obj)[:n], _read(obj.data, "bundle_id")[:n],
                                     context.collection)
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        settings.guide_object = guides
        settings.guide_mode = "CURVE"
        for item in context.selected_objects:
            item.select_set(False)
        guides.select_set(True)
        context.view_layer.objects.active = guides
        return {"FINISHED"}


class CARD2STRAND_OT_density(bpy.types.Operator):
    """Set density and resolution without changing the source or styling"""
    bl_idname = "card2strand.density"
    bl_label = "Strand Density"
    bl_options = {"UNDO"}
    final: bpy.props.BoolProperty(default=False)

    def execute(self, context):
        settings = context.scene.card2strand
        settings.n_strands = 50000 if self.final else 5000
        settings.points_per_strand = 28
        return {"FINISHED"}


def _audit_frames(scene, settings) -> list[int]:
    if not settings.audit_frame_range:
        return [scene.frame_current]
    samples = np.linspace(scene.frame_start, scene.frame_end, max(2, settings.audit_samples))
    return sorted(set(np.rint(samples).astype(int).tolist()))


def _sample_range(scene, frames, measure):
    current, subframe = scene.frame_current, scene.frame_subframe
    results = {}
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


def _range_label(frames):
    return f"F{frames[0]}..{frames[-1]} ({len(frames)}f)"


class CARD2STRAND_OT_audit(bpy.types.Operator):
    """Verify evaluated roots against the live cards and detect bends over 90 degrees"""
    bl_idname = "card2strand.audit"
    bl_label = "Check Live Binding"

    def execute(self, context):
        settings = context.scene.card2strand
        try:
            obj = _resolve_curves_obj(context, settings)
            frames = _audit_frames(context.scene, settings)
            if len(frames) == 1:
                settings.last_status = audit_live(obj)
                braid = braid_of(obj)
                if braid:
                    settings.last_status += " | Braid " + audit_live(braid)
            else:
                child = braid_of(obj) if obj else None
                targets = [obj, child] if child else [obj]
                samples = _sample_range(context.scene, frames,
                                        lambda: [audit_live(o, metrics=True) for o in targets])
                parts = [_range_label(frames)]
                for i in range(len(targets)):
                    worst = max(frames, key=lambda f: samples[f][i][1])
                    label, error, _ = samples[worst][i]
                    minimum = min(rows[i][2] for rows in samples.values())
                    prefix = "Braid " if i else ""
                    parts.append(f"{prefix}worst F{worst} | {label} {error:.4f} mm | "
                                 f"0 folds | min segment {minimum:.3f} mm")
                settings.last_status = " | ".join(parts)
        except Exception as exc:
            settings.last_status = str(exc)
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self.report({"INFO"}, settings.last_status)
        return {"FINISHED"}


def _world_points(context, obj):
    matrix = np.array(obj.evaluated_get(context.evaluated_depsgraph_get()).matrix_world)
    positions = _evaluated(obj) @ matrix[:3, :3].T + matrix[:3, 3]
    if positions.shape[:2] != (len(obj.data.curves), obj["c2s_steps"]):
        raise ValueError("Strand topology changed. Regenerate the hair.")
    return positions


def _crossing_score(row):
    # After segment three is a subset of main. Use it only to break ties.
    return row[0] + sum(row[2:]), row[1]


class CARD2STRAND_OT_intersections(bpy.types.Operator):
    """Count strand centreline crossings per mesh, including accessories"""
    bl_idname = "card2strand.intersections"
    bl_label = "Check Intersections"

    def execute(self, context):
        settings = context.scene.card2strand
        obj = _resolve_curves_obj(context, settings)
        try:
            if not obj or not obj.get("c2s_main"):
                raise ValueError("Generate a Next Gen groom first.")
            child = braid_of(obj)
            frames = _audit_frames(context.scene, settings)

            def measure():
                positions = _world_points(context, obj)
                braid = _world_points(context, child) if child else None
                report = intersection_report if len(frames) == 1 else intersection_counts
                return report(settings, positions, obj["c2s_main"], braid)

            legend = bpy.app.translations.pgettext_iface("Main / after segment 3 / crown")
            if child:
                legend += " / " + bpy.app.translations.pgettext_iface("Separate Braid")
            if len(frames) == 1:
                settings.last_status = f"F{context.scene.frame_current} | {legend} | {measure()}"
            else:
                samples = _sample_range(context.scene, frames, measure)
                worst = {}
                for f, counts in samples.items():
                    for name, row in counts.items():
                        if name not in worst or _crossing_score(row) > _crossing_score(worst[name][1]):
                            worst[name] = f, row
                parts = [_range_label(frames), f"worst {legend}"]
                for name, (f, row) in worst.items():
                    parts.append(f"{name} " + "/".join(map(str, row)) + f" (@F{f})")
                settings.last_status = " | ".join(parts)
        except Exception as exc:
            settings.last_status = str(exc)
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self.report({"INFO"}, settings.last_status)
        return {"FINISHED"}


class CARD2STRAND_OT_generate(bpy.types.Operator):
    """Generate volumetric 3D hair curves from hair-card mesh islands"""

    bl_idname = "card2strand.generate"
    bl_label = "Generate Volumetric Strands"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context):
        settings = context.scene.card2strand
        curves_obj = None
        try:
            if context.mode != "OBJECT":
                raise ValueError("Switch to Object Mode to generate hair.")
            live = settings.pipeline == "NEXT_GEN"
            name = settings.output_name.strip() or ("Hair • Silk" if live else "HairStrands_18k")
            previous = previous_output(name, settings.replace_existing)
            source_obj, cards, topo, scalp_data, collider_data, head_center, layout, rotation = _extract_and_classify(
                context, settings
            )
            if not cards:
                raise ValueError(
                    f"No valid outer hair cards detected ({topo['total_islands']} raw islands). "
                    "Lower 'Min Island Tris' / 'Min Lock Length' or disable 'Deduplicate Inner Shells'."
                )

            tex_rgb = None
            if settings.sample_uv_colors:
                if settings.texture_override is not None:
                    tex_rgb = extract_blender_image_linear_rgb(settings.texture_override)
                else:
                    slot_imgs = find_material_diffuse_images(source_obj)
                    if live and len(slot_imgs) > 1:
                        tex_rgb = {idx: arr for idx, img in slot_imgs.items()
                                   if (arr := extract_blender_image_linear_rgb(img)) is not None} or None
                    else:
                        img = next(iter(slot_imgs.values()), None) or find_material_diffuse_image(source_obj)
                        tex_rgb = extract_blender_image_linear_rgb(img)

            # Generate into an editable collection in this view layer, even when
            # the driver mesh is linked or hidden in a rig-only collection.
            target_col = context.collection
            if target_col.library or target_col.hide_render or target_col.hide_viewport:
                target_col = context.scene.collection
            if live:
                curves_obj, summary = generate_live(
                    source_obj, layout, head_center, rotation, tex_rgb, settings, target_col, name)
            else:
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

                curves_obj = create_hair_curves_object(
                    name=name, result=res, collection=target_col,
                    replace_existing=False, surface_object=settings.scalp_mesh,
                )
                st = res["stats"]
                modes = ", ".join(f"{k}:{v}" for k, v in sorted(st["param_mode_counts"].items()))
                summary = (
                    f"Generated {st['n_strands']:,}x{st['m_points']} strands from {st['cards_count']} cards "
                    f"({modes}) in {st['elapsed_sec']:.2f}s | "
                    f"UV color: {'ON' if st['sampled_uv_colors'] else 'OFF'} | "
                    f"snapped: {st['snapped_roots']} | pushed: {st['collider_pushed_pts']}"
                )

            if settings.create_material:
                curves_obj.data.materials.append(_material(curves_obj, settings))
                braid = braid_of(curves_obj)
                if braid:
                    braid.data.materials.append(_material(braid, settings))
            for o in context.selected_objects:
                o.select_set(False)
            curves_obj.select_set(True)
            context.view_layer.objects.active = curves_obj
            if settings.hide_source_hair:
                if not source_obj.library:
                    source_obj.hide_render = True
                source_obj.hide_set(True)
            settings.source_mesh = source_obj
            settings.export_curves_obj = curves_obj
            # Keep the previous result intact until binding and shading have succeeded.
            if previous:
                remove_output(previous)
                curves_obj.name = curves_obj.data.name = name
                braid = braid_of(curves_obj)
                if braid:
                    braid.name = braid.data.name = name+" • Braid"

        except Exception as exc:
            if curves_obj:
                remove_output(curves_obj)
            settings.last_status = str(exc)
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}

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
        for target in (braid_of(curves_obj), curves_obj):
            if not target:
                continue
            mat = _material(target, settings)
            slots = target.data.materials
            old = slots[0] if slots else None
            if slots:
                slots[0] = mat
            else:
                slots.append(mat)
            if old and old.get("c2s_generated") and not old.users:
                bpy.data.materials.remove(old)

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
            if curves_obj.get("c2s_socket"):
                audit_live(curves_obj)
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
                f" | verified {v['imported_curves']:,} curves at {v['checked_frames']}, "
                f"radius={'OK' if v['has_radius'] else 'MISSING'}, "
                f"err={v['max_pos_err_m']} m"
            )
        msg = f"Exported {rep['filepath']} ({size_mb:.2f} MB, f{f_start}-{f_end}){v_str}"
        settings.last_status = msg
        self.report({"INFO"}, msg)
        return {"FINISHED"}


CLASSES = (
    CARD2STRAND_OT_guides,
    CARD2STRAND_OT_density,
    CARD2STRAND_OT_audit,
    CARD2STRAND_OT_intersections,
    CARD2STRAND_OT_analyze_cards,
    CARD2STRAND_OT_generate,
    CARD2STRAND_OT_build_material,
    CARD2STRAND_OT_export_alembic,
)
