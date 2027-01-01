"""Headless Blender 4.2+/5.3+ integration test for the Card2Strand addon.

Run via:
    blender --background --factory-startup --python-exit-code 1 -P tests/test_blender_integration.py
"""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile

try:
    import bpy
except ImportError:
    from unittest import SkipTest
    raise SkipTest("Run with Blender --background -P tests/test_blender_integration.py") from None
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import card2strand


def _create_double_shell_hair_object(
    name: str = "TestHairCards",
) -> tuple[bpy.types.Object, bpy.types.Image]:
    """Create a 2-lock double-shell hair-card mesh (V-axis + 90-deg U-axis) and diffuse texture."""
    from tests.test_core_algorithm import _make_double_shell_card

    v1, f1, uv1 = _make_double_shell_card(
        x_center=-0.04, y_outer=-0.10, thickness=0.010,
        z_top=1.38, length=0.22, width=0.045, rotate_uv_90=False,
    )
    v2, f2, uv2 = _make_double_shell_card(
        x_center=0.04, y_outer=-0.10, thickness=0.012,
        z_top=1.38, length=0.22, width=0.045, rotate_uv_90=True,
    )
    verts = np.vstack([v1, v2])
    faces = np.vstack([f1, f2 + len(v1)])
    uvs = np.vstack([uv1, uv2])

    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts.tolist(), [], faces.tolist())
    mesh.update()

    uv_layer = mesh.uv_layers.new(name="UVMap")
    for poly in mesh.polygons:
        for li in poly.loop_indices:
            vi = mesh.loops[li].vertex_index
            uv_layer.data[li].uv = (float(uvs[vi, 0]), float(uvs[vi, 1]))

    # Create packed synthetic diffuse texture (warm gold -> rose streak gradient)
    img = bpy.data.images.new("TestHairDiffuse", width=32, height=32, alpha=True)
    px = np.ones((32, 32, 4), dtype=np.float32)
    xs = np.linspace(0.0, 1.0, 32, dtype=np.float32)
    px[:, :, 0] = 0.85 * (1.0 - xs[None, :]) + 0.95 * xs[None, :]
    px[:, :, 1] = 0.72 * (1.0 - xs[None, :]) + 0.35 * xs[None, :]
    px[:, :, 2] = 0.45 * (1.0 - xs[None, :]) + 0.55 * xs[None, :]
    img.pixels.foreach_set(px.ravel())

    mat = bpy.data.materials.new("TestCardMat")
    if mat.node_tree is None:
        mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    tex_node = nt.nodes.new("ShaderNodeTexImage")
    tex_node.image = img
    nt.links.new(tex_node.outputs["Color"], bsdf.inputs["Base Color"])
    mesh.materials.append(mat)

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj, img


def _create_sphere_mesh(name: str, center: tuple[float, float, float], radius: float) -> bpy.types.Object:
    from tests.test_core_algorithm import _make_uv_sphere

    v, f = _make_uv_sphere(np.array(center, dtype=np.float64), radius, n_lat=12, n_lon=18)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(v.tolist(), [], f.tolist())
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def run_integration_test() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)

    # 1. Register addon cleanly
    card2strand.register()
    assert hasattr(bpy.context.scene, "card2strand"), "Scene.card2strand property missing after register()"

    # 2. Build test scene (double-shell cards + scalp + head collider)
    hair_obj, _img = _create_double_shell_hair_object()
    scalp_obj = _create_sphere_mesh("TestScalp", (0.0, 0.0, 1.33), 0.086)
    collider_obj = _create_sphere_mesh("TestCollider", (0.0, 0.0, 1.30), 0.085)

    settings = bpy.context.scene.card2strand
    settings.pipeline = "CLASSIC"
    settings.source_mesh = hair_obj
    settings.scalp_mesh = scalp_obj
    settings.collider_mesh = collider_obj
    settings.n_strands = 18_000
    settings.points_per_strand = 16
    settings.output_name = "TestHair_18k"
    settings.sample_uv_colors = True
    settings.create_material = True

    # 3. Analyze Cards operator
    res_analyze = bpy.ops.card2strand.analyze_cards()
    assert res_analyze == {"FINISHED"}, f"Analyze failed: {res_analyze}"
    assert "2 outer cards" in settings.last_status, f"Unexpected analyze status: {settings.last_status}"
    assert "2 inner skipped" in settings.last_status, f"Unexpected analyze status: {settings.last_status}"
    print("[OK] Analyze:", settings.last_status)

    # 4. Generate 18,000 Volumetric Strands operator
    res_gen = bpy.ops.card2strand.generate()
    assert res_gen == {"FINISHED"}, f"Generate failed: {res_gen}"
    print("[OK] Generate:", settings.last_status)

    curves_obj = bpy.data.objects.get("TestHair_18k")
    assert curves_obj is not None and curves_obj.type == "CURVES", "Generated CURVES object missing!"
    cdata = curves_obj.data
    assert len(cdata.curves) == 18_000, f"Expected 18000 curves, got {len(cdata.curves)}"
    assert len(cdata.points) == 18_000 * 16, f"Expected {18_000 * 16} points, got {len(cdata.points)}"
    for attr_name in ("position", "radius", "curve_id", "card_id", "is_flyaway", "hair_uv", "hair_color"):
        assert attr_name in cdata.attributes, f"Missing curve attribute: {attr_name}"

    assert (
        len(cdata.materials) == 1 and cdata.materials[0] is not None
    ), "Principled Hair material not assigned!"
    mat = cdata.materials[0]
    bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_HAIR_PRINCIPLED"), None)
    assert bsdf is not None, "Principled Hair BSDF node missing from generated material!"

    # Verify rebuild material operator
    settings.mat_roughness = 0.22
    res_mat = bpy.ops.card2strand.build_material()
    assert res_mat == {"FINISHED"}, f"Rebuild material failed: {res_mat}"

    # 5. Export static & animated Alembic (.abc) with round-trip verification
    with tempfile.TemporaryDirectory() as tmpdir:
        abc_static = Path(tmpdir) / "hair_static.abc"
        settings.export_curves_obj = curves_obj
        settings.alembic_filepath = str(abc_static)
        settings.alembic_use_scene_range = False
        settings.alembic_frame_start = 1
        settings.alembic_frame_end = 1
        settings.alembic_verify = True
        res_abc = bpy.ops.card2strand.export_alembic()
        assert res_abc == {"FINISHED"}, f"Static Alembic export failed: {res_abc}"
        assert abc_static.is_file() and abc_static.stat().st_size > 1024, "Static .abc missing or empty!"
        assert "err=0.0 m" in settings.last_status, f"Unexpected static verify status: {settings.last_status}"
        print("[OK] Static Alembic:", settings.last_status)

        abc_anim = Path(tmpdir) / "hair_anim.abc"
        settings.alembic_filepath = str(abc_anim)
        settings.alembic_frame_start = 1
        settings.alembic_frame_end = 3
        settings.alembic_anim_time_tag = True
        settings.alembic_verify = True
        res_abc2 = bpy.ops.card2strand.export_alembic()
        assert res_abc2 == {"FINISHED"}, f"Animated Alembic export failed: {res_abc2}"
        assert abc_anim.is_file() and abc_anim.stat().st_size > 1024, "Animated .abc missing or empty!"
        # Ensure temporary AnimTimeTag modifier was cleaned up
        assert "C2S_AnimTimeTag" not in curves_obj.modifiers, "Temporary AnimTimeTag modifier leaked!"
        print("[OK] Animated Alembic:", settings.last_status)

    # 6. Unregister cleanly
    card2strand.unregister()
    assert not hasattr(bpy.context.scene, "card2strand"), "Scene.card2strand still present after unregister()"
    print("BLENDER_INTEGRATION_OK")


if __name__ == "__main__":
    run_integration_test()
