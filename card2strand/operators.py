"""Blender Operators for Card2Strand Hair Generator."""
from __future__ import annotations

from collections import Counter
from typing import Any

import bpy

from .blender_ops import create_hair_curves_object, export_curves_to_alembic
from .blender_ops.clearance import intersection_counts, intersection_report
from .blender_ops.curves_builder import braid_of, previous_output, remove_output
from .blender_ops.guide_curves import editable_guides
from .blender_ops.live_groom import _evaluated, _read, audit_live, generate_live
from .core import GenerationConfig, generate_strands_from_card_meshes
from .operator_utils import (
    _audit_frames,
    _crossing_score,
    _extract_and_classify,
    _load_card_textures,
    _material,
    _range_label,
    _resolve_curves_obj,
    _resolve_source_mesh,
    _sample_range,
    _world_points,
)

__all__ = [
    "_resolve_source_mesh", "_resolve_curves_obj", "_extract_and_classify", "_load_card_textures",
    "_material", "_audit_frames", "_sample_range", "_range_label", "_world_points", "_crossing_score",
    "CARD2STRAND_OT_guides", "CARD2STRAND_OT_density", "CARD2STRAND_OT_audit",
    "CARD2STRAND_OT_intersections", "CARD2STRAND_OT_analyze_cards", "CARD2STRAND_OT_generate",
    "CARD2STRAND_OT_build_material", "CARD2STRAND_OT_export_alembic", "CLASSES",
]


class CARD2STRAND_OT_analyze_cards(bpy.types.Operator):
    """Inspect hair-card UV islands, outer/inner shell pairing, and sculpted thickness"""

    bl_idname = "card2strand.analyze_cards"
    bl_label = "Analyze Hair Cards"
    bl_options = {"REGISTER"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        settings = context.scene.card2strand
        try:
            source_obj, _, topo, _, _, _, layout, _ = _extract_and_classify(context, settings)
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
            summary += (
                f" | {len(layout.main)} main, {len(layout.cap)} cap, "
                f"{excluded['inward']} inward, {excluded['low']} low, "
                f"{excluded['fragment']} fragments | "
                f"{'full head' if layout.full_head else 'partial groom'}"
            )
        settings.last_status = summary
        self.report({"INFO"}, summary)
        return {"FINISHED"}


class CARD2STRAND_OT_guides(bpy.types.Operator):
    """Create editable guides from the live groom. Edit the curves, then generate again"""

    bl_idname = "card2strand.create_guides"
    bl_label = "Create Editable Guides"
    bl_options = {"UNDO"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        settings = context.scene.card2strand
        obj = _resolve_curves_obj(context, settings)
        try:
            if obj is None:
                raise ValueError("Select a Next Gen output first.")
            audit_live(obj)
            n = obj["c2s_main"]
            guides = editable_guides(
                obj, _evaluated(obj)[:n], _read(obj.data, "bundle_id")[:n], context.collection
            )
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

    def execute(self, context: bpy.types.Context) -> set[str]:
        settings = context.scene.card2strand
        settings.n_strands = 50000 if self.final else 5000
        settings.points_per_strand = 28
        return {"FINISHED"}


class CARD2STRAND_OT_audit(bpy.types.Operator):
    """Verify evaluated roots against the live cards and detect bends over 90 degrees"""

    bl_idname = "card2strand.audit"
    bl_label = "Check Live Binding"

    def execute(self, context: bpy.types.Context) -> set[str]:
        settings = context.scene.card2strand
        try:
            obj = _resolve_curves_obj(context, settings)
            frames = _audit_frames(context.scene, settings)
            if len(frames) == 1:
                settings.last_status = audit_live(obj)
                braid = braid_of(obj)
                if braid:
                    settings.last_status += f" | Braid {audit_live(braid)}"
            else:
                child = braid_of(obj) if obj else None
                targets = [obj, child] if child else [obj]
                samples = _sample_range(
                    context.scene, frames, lambda: [audit_live(o, metrics=True) for o in targets]
                )
                parts = [_range_label(frames)]
                for i in range(len(targets)):
                    worst = max(frames, key=lambda f: samples[f][i][1])
                    label, error, _ = samples[worst][i]
                    minimum = min(rows[i][2] for rows in samples.values())
                    prefix = "Braid " if i else ""
                    parts.append(
                        f"{prefix}worst F{worst} | {label} {error:.4f} mm | "
                        f"0 folds | min segment {minimum:.3f} mm"
                    )
                settings.last_status = " | ".join(parts)
        except Exception as exc:
            settings.last_status = str(exc)
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self.report({"INFO"}, settings.last_status)
        return {"FINISHED"}


class CARD2STRAND_OT_intersections(bpy.types.Operator):
    """Count strand centreline crossings per mesh, including accessories"""

    bl_idname = "card2strand.intersections"
    bl_label = "Check Intersections"

    def execute(self, context: bpy.types.Context) -> set[str]:
        settings = context.scene.card2strand
        obj = _resolve_curves_obj(context, settings)
        try:
            if not obj or not obj.get("c2s_main"):
                raise ValueError("Generate a Next Gen groom first.")
            child = braid_of(obj)
            frames = _audit_frames(context.scene, settings)

            def measure() -> Any:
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
                worst: dict[str, tuple[int, tuple[Any, ...]]] = {}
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

    def execute(self, context: bpy.types.Context) -> set[str]:
        settings = context.scene.card2strand
        curves_obj = None
        try:
            if context.mode != "OBJECT":
                raise ValueError("Switch to Object Mode to generate hair.")
            live = settings.pipeline == "NEXT_GEN"
            name = settings.output_name.strip() or ("Hair • Silk" if live else "HairStrands_18k")
            previous = previous_output(name, settings.replace_existing)
            source_obj, cards, topo, scalp_data, collider_data, head_center, layout, rotation = (
                _extract_and_classify(context, settings)
            )
            if not cards:
                raise ValueError(
                    f"No valid outer hair cards detected ({topo['total_islands']} raw islands). "
                    "Lower 'Min Island Tris' / 'Min Lock Length' or disable 'Deduplicate Inner Shells'."
                )

            tex_rgb = _load_card_textures(source_obj, settings, live)

            # Generate into an editable collection in this view layer, even when
            # the driver mesh is linked or hidden in a rig-only collection.
            target_col = context.collection
            if target_col.library or target_col.hide_render or target_col.hide_viewport:
                target_col = context.scene.collection
            if live:
                curves_obj, summary = generate_live(
                    source_obj, layout, head_center, rotation, tex_rgb, settings, target_col, name
                )
            else:
                cfg = GenerationConfig(
                    n_strands=settings.n_strands, points_per_strand=settings.points_per_strand,
                    seed=settings.seed, ignore_uv=settings.ignore_uv, clump_strength=settings.clump_strength,
                    noise_amp_mm=settings.noise_amp_mm, flyaway_ratio=settings.flyaway_ratio,
                    thickness_scale=settings.thickness_scale, root_radius_mm=settings.root_radius_mm,
                    tip_radius_ratio=settings.tip_radius_ratio,
                    snap_roots_to_scalp=settings.snap_roots_to_scalp,
                    max_root_snap_mm=settings.max_root_snap_mm,
                    collider_clearance_mm=settings.collider_clearance_mm,
                    sample_uv_colors=settings.sample_uv_colors,
                )
                res = generate_strands_from_card_meshes(
                    cards, head_center=head_center, config=cfg, scalp_mesh=scalp_data,
                    collider_mesh=collider_data,
                    texture_linear_rgb=None if isinstance(tex_rgb, dict) else tex_rgb,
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
                    braid.name = braid.data.name = name + " • Braid"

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

    def execute(self, context: bpy.types.Context) -> set[str]:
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

        msg = (
            f"Assigned material '{mat.name}' to '{curves_obj.name}' "
            f"(hair_color={'ON' if has_color else 'OFF'})"
        )
        settings.last_status = msg
        self.report({"INFO"}, msg)
        return {"FINISHED"}


class CARD2STRAND_OT_export_alembic(bpy.types.Operator):
    """Export target CURVES object to Alembic (.abc) with Blender 5.3 AnimTimeTag support"""

    bl_idname = "card2strand.export_alembic"
    bl_label = "Export Curves to Alembic (.abc)"
    bl_options = {"REGISTER"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        settings = context.scene.card2strand
        curves_obj = _resolve_curves_obj(context, settings)
        if curves_obj is None:
            self.report({"ERROR"}, "Select a CURVES object or assign 'Curves Object' first.")
            return {"CANCELLED"}

        if not settings.alembic_filepath.strip():
            self.report({"ERROR"}, "Specify a valid Alembic (.abc) output path.")
            return {"CANCELLED"}

        if settings.alembic_use_scene_range:
            f_start, f_end = context.scene.frame_start, context.scene.frame_end
        else:
            f_start, f_end = settings.alembic_frame_start, settings.alembic_frame_end

        try:
            if curves_obj.get("c2s_socket"):
                audit_live(curves_obj)
            rep = export_curves_to_alembic(
                curves_obj, settings.alembic_filepath, frame_start=f_start, frame_end=f_end,
                use_anim_time_tag=settings.alembic_anim_time_tag, verify_roundtrip=settings.alembic_verify,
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
    CARD2STRAND_OT_guides, CARD2STRAND_OT_density, CARD2STRAND_OT_audit,
    CARD2STRAND_OT_intersections, CARD2STRAND_OT_analyze_cards, CARD2STRAND_OT_generate,
    CARD2STRAND_OT_build_material, CARD2STRAND_OT_export_alembic,
)
