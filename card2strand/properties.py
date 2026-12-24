"""Blender Scene property definitions for Card2Strand Hair Generator."""
from __future__ import annotations

import bpy
from bpy.props import (
    BoolProperty,
    FloatProperty,
    FloatVectorProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)


def _poll_mesh(self, obj: bpy.types.Object) -> bool:
    return obj is not None and obj.type == "MESH"


def _poll_curves(self, obj: bpy.types.Object) -> bool:
    return obj is not None and obj.type == "CURVES"


class Card2StrandSettings(bpy.types.PropertyGroup):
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
        description="Optional watertight head/neck collider mesh for initial clearance guard",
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
        description="Pair stitched double-sided hair shells, skip inner back-shells, and measure sculpted thickness",
        default=True,
    )
    skip_crown_cap: BoolProperty(
        name="Skip Crown Cap Dome",
        description="Exclude the largest skull-hugging upper crown dome cluster (useful when keeping a separate crown underlay)",
        default=False,
    )
    min_island_tris: IntProperty(
        name="Min Island Tris",
        description="Ignore micro UV islands with fewer triangles than this threshold",
        default=8,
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
        default=18_000,
        min=100,
        max=200_000,
        soft_min=1_000,
        soft_max=50_000,
    )
    points_per_strand: IntProperty(
        name="Points / Strand",
        description="Number of control points along each curve",
        default=16,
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
        description="Base strand radius at root in millimeters (0.33 mm calibrated for 18k strands)",
        default=0.33,
        min=0.05,
        max=2.5,
        precision=3,
    )
    tip_radius_ratio: FloatProperty(
        name="Tip Radius Ratio",
        description="Fraction of root radius retained at strand tip",
        default=0.30,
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
        description="Only snap roots within this distance (protects detached ponytail tie roots; 0 = snap all)",
        default=36.0,
        min=0.0,
        max=500.0,
        precision=1,
    )
    collider_clearance_mm: FloatProperty(
        name="Collider Clearance (mm)",
        description="Minimum clearance pushed outside the Head Collider mesh",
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
        default=0.26,
        min=0.05,
        max=1.0,
        precision=2,
    )
    mat_radial_roughness: FloatProperty(
        name="Radial Roughness",
        description="Chiang azimuthal/radial roughness",
        default=0.34,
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
        default="HairStrands_18k",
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
        default="//hair_strands_18k.abc",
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
        description="Attach temporary zero-offset SceneTime GN modifier during animated export so frames 2..N are not skipped",
        default=True,
    )
    alembic_verify: BoolProperty(
        name="Verify Round-Trip",
        description="Temporarily re-import the exported .abc to verify curve count, radius, and position error",
        default=True,
    )

    # --- UI foldouts & status readout ---
    show_topology_panel: BoolProperty(name="Topology & Shell Filter", default=True)
    show_shading_panel: BoolProperty(name="Color & Material", default=True)
    show_alembic_panel: BoolProperty(name="Alembic Export", default=False)
    last_status: StringProperty(name="Last Status", default="")
