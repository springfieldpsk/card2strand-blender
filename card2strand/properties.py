"""Blender Scene property definitions for Card2Strand Hair Generator."""
from __future__ import annotations

from typing import Any

import bpy
from bpy.props import (
    BoolProperty,
    EnumProperty,
    FloatProperty,
    FloatVectorProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)


def _poll_mesh(self: Any, obj: bpy.types.Object | None) -> bool:
    return obj is not None and obj.type == "MESH"


def _poll_curves(self: Any, obj: bpy.types.Object | None) -> bool:
    return obj is not None and obj.type == "CURVES"


def _poll_guide(self: Any, obj: bpy.types.Object | None) -> bool:
    return obj is not None and obj.type == "CURVE"


def _switch_pipeline(settings: Card2StrandSettings, context: bpy.types.Context | None) -> None:
    live = settings.pipeline == "NEXT_GEN"
    settings.n_strands = 5000 if live else 18000
    settings.points_per_strand = 28 if live else 16
    settings.min_island_tris = 2 if live else 8
    settings.tip_radius_ratio = .08 if live else .30
    if settings.output_name in {"HairStrands_18k", "Hair • Silk"}:
        settings.output_name = "Hair • Silk" if live else "HairStrands_18k"


class Card2StrandSettings(bpy.types.PropertyGroup):
    pipeline: EnumProperty(
        name="Pipeline", translation_context="Card2Strand", items=[
            ("NEXT_GEN", "Next Gen", "UV isolines, secondary locks and live Surface Follow"),
            ("CLASSIC", "Classic", "Static volumetric scatter, optional scalp snap and UV-less fallback"),
        ], default="NEXT_GEN", update=_switch_pipeline,
    )
    flow_axis: EnumProperty(
        name="Across Strand", items=[
            ("AUTO", "Auto per Island", "Find the transverse UV axis on each card"),
            ("U", "U", "Trace constant U along V"),
            ("V", "V", "Trace constant V along U"),
            ("FIELD", "Float Attribute", "Trace a transverse Float point attribute on the evaluated mesh"),
        ], default="AUTO",
    )
    flow_attribute: StringProperty(name="Flow Attribute", default="strand_u")
    reverse_flow: BoolProperty(name="Reverse Roots / Tips", default=False)
    smart_filter: BoolProperty(name="Smart Card Filter", default=True,
        description="Reject low, inward and fragment islands only when a full head is detected")
    head_radius_mm: FloatProperty(name="Head Radius (mm, 0 = Auto)", min=0., max=2000., default=0.,
        description="Approximate transverse skull radius, measured from Head Center")
    low_root_cut: FloatProperty(name="Minimum Top / Radius", default=.12, min=-2., max=1.,
        description="Skip islands with their highest point below this fraction of head radius")
    region_density: BoolProperty(name="Regional Density", default=True)
    density_back: FloatProperty(name="Back & Tail", min=0, max=100, default=63)
    density_front: FloatProperty(name="Bangs", min=0, max=100, default=22)
    density_side: FloatProperty(name="Side Locks", min=0, max=100, default=14)
    density_accent: FloatProperty(name="Accent Reserve", min=0, max=100, default=1,
        description="Reserve paths for uncommon texture hues in addition to normal regional coverage")
    accent_threshold: FloatProperty(name="Color Distance", min=.02, max=1, default=.13,
        description="Normalized RGB distance from median chromaticity, higher is more selective")
    generate_crown: BoolProperty(name="Generate Crown", default=True,
        description="Fit a separate combed crown when upper scalp coverage is detected")
    crown_ratio: FloatProperty(name="Extra Crown / Main", min=.01, max=1., default=.21, subtype="FACTOR")
    crown_part: FloatProperty(name="Parting Bias", min=-.65, max=.65, default=0.)
    crown_loft: FloatProperty(name="Crown Loft (mm)", min=-30., max=30., default=0.)
    crown_guard: FloatProperty(name="Suppress Top Wisps", min=0., max=1., default=.95, subtype="FACTOR")
    show_regions_panel: BoolProperty(name="Density & Crown", default=True)
    bundle_size: IntProperty(name="Strands per Lock", default=86, min=2, max=1024)
    sweep: FloatProperty(name="Sweep", translation_context="Card2Strand", min=0, max=3, default=1.38)
    spread: FloatProperty(name="Spread", translation_context="Card2Strand", min=0, max=3, default=.76)
    volume_clump: FloatProperty(name="Tip Clumping", min=0, max=3, default=1.62)
    stagger: FloatProperty(name="Tip Stagger", min=0, max=3, default=.80)
    contrast: FloatProperty(name="Tone Contrast", min=0, max=3, default=1.68)
    radius_scale: FloatProperty(name="Body Radius Scale", min=.05, max=2, default=.72)
    max_shift_mm: FloatProperty(name="Max Shift (mm)", min=.01, max=100, default=30)
    wisp_fraction: FloatProperty(name="Wisp Fraction", min=0, max=.25, default=.015, precision=3)
    undercoat: FloatProperty(name="Back Undercoat", min=0, max=1, default=.28)
    flyaway_scale: FloatProperty(name="Flyaway Reach", min=0, max=3, default=.80)
    fringe_layers: BoolProperty(name="Layer Front Bangs", default=False,
        description="Split front tips into base, ridges and wisps relative to Head Center (+Z up, -Y front)")
    fringe_width_mm: FloatProperty(name="Half Width (mm)", min=1, max=500, default=85)
    fringe_front_mm: FloatProperty(name="Front Distance (mm)", min=0, max=500, default=35)
    fringe_height_mm: FloatProperty(name="Tip Z Range (± mm)", min=1, max=500, default=75)
    window_strength: FloatProperty(name="Window Sheen", min=0, max=2, default=.28,
        description="Camera-only Kajiya-Kay highlight, zero disables this lobe")
    window_light_obj: PointerProperty(name="Window Light Ref", type=bpy.types.Object,
        description="Optional light or object defining the Kajiya-Kay window sheen direction")
    show_volume_panel: BoolProperty(name="Secondary Locks", default=False)
    crown_blend: FloatProperty(name="Blend Crown Roots", min=0., max=1., default=.85)
    crown_softness: FloatProperty(name="Feather Crown Edge", min=0., max=1., default=.95)
    temple_sweep: FloatProperty(name="Temple Hairline", min=0., max=1., default=.90)
    crown_color_match: FloatProperty(name="Match Crown Color", min=0., max=1., default=.85,
        description="Blend crown and braid color from nearby upper hair roots instead of one global median")
    crown_part_depth: FloatProperty(name="Parting Depth", min=0., max=1., default=.65,
        description="Add parting crease depth and keep front transition roots hugged to main locks")
    tail_gather: FloatProperty(name="Ponytail Gathering", min=0., max=1., default=.56)
    tail_fullness: FloatProperty(name="Ponytail Fullness", min=0., max=1., default=.62)
    tail_curl: FloatProperty(name="Follow Tip Curl", min=0., max=1., default=.28)
    rear_fill: FloatProperty(name="Close Rear Gaps", min=0., max=1., default=.83)
    braid_mode: EnumProperty(name="Separate Braid", default="AUTO", items=[
        ("AUTO", "Detect Crown Band", "Look for a distinct arch joining the temples"),
        ("CURVE", "Curve Object", "Weave over each open spline in head space"),
        ("OFF", "Off", "Skip the separate plait")])
    braid_bind_mode: EnumProperty(
        name="Braid Binding",
        default="RIGID",
        items=[
            ("RIGID", "Skull Rigid", "Follow the three-anchor upper scalp frame for headband braids"),
            (
                "SURFACE",
                "Deformable Cards",
                "Anchor the braid spine onto deforming hair cards so hanging braids bend in animation",
            ),
        ],
    )
    braid_object: PointerProperty(name="Braid Path", type=bpy.types.Object, poll=_poll_guide)
    braid_width: FloatProperty(name="Width / Head Radius", min=.02, max=.6, default=.20)
    braid_pitch: FloatProperty(name="Pitch / Head Radius", min=.12, max=2., default=.46)
    braid_outset: FloatProperty(name="Band Offset (mm)", min=-30., max=30., default=0.)
    braid_strands: IntProperty(name="Fibres per Braid", min=30, max=10000, default=2700)
    braid_variation: FloatProperty(name="Braid Variation", min=0., max=1., default=.80)
    braid_taper_stagger: FloatProperty(name="Taper Braid Ends", min=0., max=1., default=.75,
        description="Stagger and tuck braid fibre ends into the hair shell")
    guide_mode: EnumProperty(name="Guides", default="AUTO", items=[
        ("AUTO", "From Locks", "Follow the mean direction of each bundle"),
        ("CURVE", "Curve Object", "Comb with open Poly or Bezier splines at bind time"),
        ("OFF", "Off", "Do not comb the strands")])
    guide_strength: FloatProperty(name="Guide Strength", min=0., max=1., default=.28)
    guide_radius_mm: FloatProperty(name="Influence (mm)", min=.1, max=500., default=35.)
    guide_object: PointerProperty(name="Guide Curves", type=bpy.types.Object, poll=_poll_guide)
    collision_collection: PointerProperty(name="Body / Clothing", type=bpy.types.Collection,
        description="Mesh colliders below the head for bind clearance and optional live collision")
    collision_ceiling: FloatProperty(name="Upper Z / Head Radius", min=-5., max=1., default=-.56,
        description="Upper limit for body and clothing clearance in the local head frame")
    shoulder_drape: FloatProperty(
        name="Shoulder Drape",
        min=0.,
        max=1.,
        default=.75,
        description=(
            "Blend bind-pose clothing avoidance with 3D surface normals so locks drape over shoulders "
            "instead of flaring forward"
        ),
    )
    live_collision: BoolProperty(
        name="Live GN Collision",
        default=True,
        description=(
            "Add a native Geometry Nodes per-frame collision pass using the selected colliders "
            "(no Python frame handlers)"
        ),
    )
    live_collision_viewport: BoolProperty(
        name="Collision in Viewport",
        default=True,
        description=(
            "Evaluate live GN collision in the viewport "
            "(when off, runs at render and Alembic export time only)"
        ),
    )
    audit_frame_range: BoolProperty(
        name="Audit Frame Range",
        default=False,
        description=(
            "Sample binding and intersection audits across the scene frame range and report the worst frame"
        ),
    )
    audit_samples: IntProperty(name="Audit Frames", default=5, min=2, max=64,
        description="Number of evenly spaced frames sampled when auditing a frame range")
    color_calibration: FloatProperty(name="Auto Color", min=0., max=1., default=1.)
    color_ev: FloatProperty(name="Color Exposure (EV)", min=-4., max=4., default=0.)
    color_saturation: FloatProperty(name="Color Saturation", min=0., max=3., default=1.)
    # --- Input objects ---
    source_mesh: PointerProperty(
        name="Hair Cards Mesh",
        description="Source hair-card mesh object (uses active MESH if left empty)",
        type=bpy.types.Object,
        poll=_poll_mesh,
    )
    scalp_mesh: PointerProperty(
        name="Scalp Mesh",
        description="Optional cranial scalp mesh for exact root snapping and UV-less orientation",
        type=bpy.types.Object,
        poll=_poll_mesh,
    )
    collider_mesh: PointerProperty(
        name="Head Collider",
        description="Face mesh in Next Gen, or watertight head/neck mesh for Classic",
        type=bpy.types.Object,
        poll=_poll_mesh,
    )
    head_center_obj: PointerProperty(
        name="Head Center Ref",
        description="Optional empty/object marking cranial center (auto-estimated if blank)",
        type=bpy.types.Object,
    )
    use_evaluated_mesh: BoolProperty(
        name="Use Evaluated Mesh",
        description="Evaluate modifiers/armature pose on source meshes before extraction",
        default=True,
    )
    uv_layer_name: StringProperty(
        name="UV Map",
        description="Specific UV map name to use (leave blank for active UV map)",
        default="",
    )

    # --- Topology & shell deduplication ---
    deduplicate_inner_shells: BoolProperty(
        name="Deduplicate Inner Shells",
        description=(
            "Pair stitched double-sided hair shells, skip inner back-shells, and measure sculpted thickness"
        ),
        default=True,
    )
    skip_crown_cap: BoolProperty(
        name="Skip Crown Cap Dome",
        description=(
            "Exclude the largest skull-hugging upper crown dome cluster "
            "(useful when keeping a separate crown underlay)"
        ),
        default=False,
    )
    min_island_tris: IntProperty(
        name="Min Island Tris",
        description="Ignore micro UV islands with fewer triangles than this threshold",
        default=2,
        min=1,
        max=500,
    )
    min_lock_length_mm: FloatProperty(
        name="Min Lock Length (mm)",
        description="Ignore tiny accessory/trim islands shorter than this length",
        default=20.0,
        min=1.0,
        max=500.0,
        precision=1,
    )
    seam_shared_verts: IntProperty(
        name="Seam Shared Verts",
        description="Minimum shared 3D seam vertices required to pair front/back shells",
        default=8,
        min=2,
        max=200,
    )
    outward_dot_threshold: FloatProperty(
        name="Outward Dot Min",
        description="Minimum average outward normal dot product to classify an island as an outer shell",
        default=0.05,
        min=-0.5,
        max=0.95,
        precision=2,
    )

    # --- Strand generation ---
    n_strands: IntProperty(
        name="Total Strands",
        description="Total number of 3D volumetric hair curves to generate",
        default=5_000,
        min=100,
        max=200_000,
        soft_min=1_000,
        soft_max=50_000,
    )
    points_per_strand: IntProperty(
        name="Points / Strand",
        description="Number of control points along each curve",
        default=28,
        min=4,
        max=64,
    )
    seed: IntProperty(
        name="Random Seed",
        description="Deterministic random seed for Halton scatter, flyaways, and curl noise",
        default=42,
        min=0,
        max=1_000_000,
    )
    ignore_uv: BoolProperty(
        name="Ignore UV (Fallback Mode)",
        description="Force scalp-distance + PCA longitudinal extraction even when UVs exist",
        default=False,
    )
    clump_strength: FloatProperty(
        name="Clump Strength",
        description="Sub-clump tip convergence strength toward lock spines",
        default=0.62,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
    )
    noise_amp_mm: FloatProperty(
        name="Curl Noise (mm)",
        description="Root-zeroed 3-octave 3D pseudo-curl noise amplitude in millimeters",
        default=4.0,
        min=0.0,
        max=30.0,
        precision=2,
    )
    flyaway_ratio: FloatProperty(
        name="Flyaway Ratio",
        description="Fraction of fine rim-catching flyaway strands",
        default=0.04,
        min=0.0,
        max=0.35,
        subtype="FACTOR",
    )
    thickness_scale: FloatProperty(
        name="Thickness Scale",
        description="Multiplier on elliptical cross-section volume thickness",
        default=1.0,
        min=0.1,
        max=3.0,
        precision=2,
    )
    root_radius_mm: FloatProperty(
        name="Root Radius (mm)",
        description="Base radius before taper and secondary lock variation, in millimeters",
        default=0.33,
        min=0.05,
        max=2.5,
        precision=3,
    )
    tip_radius_ratio: FloatProperty(
        name="Tip Radius Ratio",
        description="Fraction of root radius retained at strand tip",
        default=0.08,
        min=0.05,
        max=1.0,
        subtype="FACTOR",
    )
    snap_roots_to_scalp: BoolProperty(
        name="Snap Roots to Scalp",
        description="Snap nearby strand roots cleanly onto the Scalp Mesh surface",
        default=True,
    )
    max_root_snap_mm: FloatProperty(
        name="Max Snap Dist (mm)",
        description=(
            "Only snap roots within this distance (protects detached ponytail tie roots; 0 = snap all)"
        ),
        default=36.0,
        min=0.0,
        max=500.0,
        precision=1,
    )
    collider_clearance_mm: FloatProperty(
        name="Collider Clearance (mm)",
        description="Target surface gap at bind time. Roots stay fixed and sharp bends are limited",
        default=2.5,
        min=0.0,
        max=25.0,
        precision=2,
    )

    # --- Color & shading ---
    sample_uv_colors: BoolProperty(
        name="Sample UV Texture Color",
        description="Sample per-point hair_color & hair_uv attributes from the diffuse texture",
        default=True,
    )
    texture_override: PointerProperty(
        name="Texture Image",
        description="Optional override diffuse image (auto-detects from source hair material if blank)",
        type=bpy.types.Image,
    )
    create_material: BoolProperty(
        name="Assign Principled Hair BSDF",
        description="Automatically build and assign an anti-flicker Chiang Principled Hair BSDF material",
        default=True,
    )
    fallback_base_color: FloatVectorProperty(
        name="Fallback Color",
        description="Base hair color used when no UV diffuse texture is sampled",
        subtype="COLOR",
        size=3,
        min=0.0,
        max=1.0,
        default=(0.55, 0.46, 0.42),
    )
    mat_roughness: FloatProperty(
        name="Roughness",
        description="Chiang longitudinal roughness",
        default=0.30,
        min=0.05,
        max=1.0,
        precision=2,
    )
    mat_radial_roughness: FloatProperty(
        name="Radial Roughness",
        description="Chiang azimuthal/radial roughness",
        default=0.38,
        min=0.05,
        max=1.0,
        precision=2,
    )
    mat_coat: FloatProperty(
        name="Coat",
        description="Chiang specular coat (keep 0.0 for minimal 4K highlight flicker)",
        default=0.0,
        min=0.0,
        max=1.0,
        precision=2,
    )
    mat_root_darkening: FloatProperty(
        name="Root Darkening",
        description="Root-end AO brightness multiplier (lower = deeper scalp shadow)",
        default=0.78,
        min=0.2,
        max=1.0,
        precision=2,
    )
    mat_backlit_translucency: FloatProperty(
        name="Backlit Translucency",
        description="Tip translucent mix weight for rim/backlight glow",
        default=0.14,
        min=0.0,
        max=0.6,
        precision=2,
    )

    # --- Output options ---
    output_name: StringProperty(
        name="Output Name",
        description="Name of the generated Blender CURVES object",
        default="Hair • Silk",
    )
    replace_existing: BoolProperty(
        name="Replace Existing",
        description="Overwrite an existing CURVES object with the same name",
        default=True,
    )
    hide_source_hair: BoolProperty(
        name="Hide Source Hair",
        description="Hide the original hair-card mesh in viewport and render after generation",
        default=False,
    )

    # --- Alembic export ---
    export_curves_obj: PointerProperty(
        name="Curves Object",
        description="CURVES object to export to Alembic (uses active CURVES if empty)",
        type=bpy.types.Object,
        poll=_poll_curves,
    )
    alembic_filepath: StringProperty(
        name="Alembic File",
        description="Destination .abc file path",
        subtype="FILE_PATH",
        default="//hair_strands.abc",
    )
    alembic_use_scene_range: BoolProperty(
        name="Animated (Scene Range)",
        description="Export Scene Frame Start..End instead of a single static frame",
        default=False,
    )
    alembic_frame_start: IntProperty(
        name="Start Frame",
        default=1,
        min=0,
    )
    alembic_frame_end: IntProperty(
        name="End Frame",
        default=1,
        min=0,
    )
    alembic_anim_time_tag: BoolProperty(
        name="Blender 5.3 AnimTimeTag Fix",
        description=(
            "Attach temporary zero-offset SceneTime GN modifier during animated export so frames 2..N "
            "are not skipped"
        ),
        default=True,
    )
    alembic_verify: BoolProperty(
        name="Verify Round-Trip",
        description=(
            "Temporarily re-import the exported .abc to verify curve count, radius, and position error"
        ),
        default=True,
    )

    # --- UI foldouts & status readout ---
    show_topology_panel: BoolProperty(name="Topology & Shell Filter", default=False)
    show_shading_panel: BoolProperty(name="Color & Material", default=False)
    show_alembic_panel: BoolProperty(name="Alembic Export", default=False)
    last_status: StringProperty(name="Last Status", default="")
