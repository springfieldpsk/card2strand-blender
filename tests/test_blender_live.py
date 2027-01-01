"""Run inside Blender with --background --factory-startup --disable-autoexec."""
from pathlib import Path
import sys
import tempfile

try:
    import bpy
except ImportError:
    from unittest import SkipTest
    raise SkipTest("Run with Blender --background -P tests/test_blender_live.py") from None
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests.test_blender_integration import _create_double_shell_hair_object

import card2strand
from card2strand.blender_ops.live_groom import _evaluated, _read, audit_live


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    card2strand.register()
    scene = bpy.context.scene
    s = scene.card2strand
    assert s.pipeline == "NEXT_GEN"
    bpy.ops.card2strand.density(final=True)
    assert (s.n_strands, s.points_per_strand) == (50_000, 28)
    bpy.ops.card2strand.density(final=False)
    assert (s.n_strands, s.points_per_strand) == (5000, 28)
    cards, image = _create_double_shell_hair_object()
    image.pack()
    cards.location = (1., .3, -.8)
    cards.rotation_euler.z = .25
    cards.scale = (.95, 1.1, 1.)
    cards.shape_key_add(name="Basis")
    key = cards.shape_key_add(name="Wave")
    for p in key.data:
        p.co.x += .05 * ((1.38 - p.co.z) / .22)**2
    for frame, value in ((1, 0.), (3, 1.)):
        key.value = value
        key.keyframe_insert("value", frame=frame)
    center = bpy.data.objects.new("Center", None)
    scene.collection.objects.link(center)
    center.location = (1., .3, .50)
    s.head_center_obj = center
    bpy.context.view_layer.objects.active = cards
    s.hide_source_hair = True
    s.n_strands = 768
    s.output_name = cards.name
    scene.frame_set(1)
    try:
        bpy.ops.card2strand.generate()
        raise AssertionError("Should not replace an existing mesh.")
    except RuntimeError as exc:
        assert "Output Name" in str(exc)
    assert cards.name in scene.objects
    s.output_name = "Live"
    assert bpy.ops.card2strand.generate() == {"FINISHED"}
    assert s.source_mesh == cards
    obj = s.export_curves_obj
    obj_name, cards_name = obj.name, cards.name
    assert obj.type == "CURVES" and cards.hide_get() and cards.hide_render
    assert len(obj.data.points) == 768 * 28 and len(obj.data.curves) == 768
    for attr in ("edge_a", "edge_b", "face_c", "edge_t", "face_t", "lift", "drift", "ext",
                 "fuzz", "radius", "hair_color", "hair_uv", "bundle_id", "fringe_layer", "curve_id"):
        assert attr in obj.data.attributes, attr
    np.testing.assert_array_equal(_read(obj.data, "curve_id"), np.arange(768))
    assert len(np.unique(_read(obj.data, "bundle_id"))) == 9
    for attr in ("lift", "drift", "ext"):
        np.testing.assert_array_equal(_read(obj.data, attr).reshape(768, 28)[:, :3], 0.)
    assert np.ptp(_read(obj.data, "lift")) > .0001
    mat = obj.data.materials[0]
    assert mat.cycles.emission_sampling == "NONE"
    assert {"BSDF_HAIR_PRINCIPLED", "BSDF_HAIR", "EMISSION"} <= {n.type for n in mat.node_tree.nodes}
    before = _evaluated(obj)
    assert bpy.ops.card2strand.generate() == {"FINISHED"}
    obj = s.export_curves_obj
    assert obj.name == obj_name
    assert sum(bool(g.get("c2s_generated")) for g in bpy.data.node_groups) == 1
    np.testing.assert_allclose(_evaluated(obj), before, atol=1.e-6)
    scene.frame_set(3)
    after = _evaluated(obj)
    np.testing.assert_allclose(before[:, 0], after[:, 0], atol=1.e-6)
    assert np.linalg.norm(after[:, -1] - before[:, -1], axis=1).mean() > .035
    print("Shape key:", audit_live(obj))
    cards.location.x += .75
    center.location.x += .75
    bpy.context.view_layer.update()
    np.testing.assert_allclose(_evaluated(obj), after + [.75, 0., 0.], atol=2.e-6)
    print("Translation:", audit_live(obj))

    with tempfile.TemporaryDirectory() as directory:
        path = str(Path(directory) / "live.blend")
        bpy.ops.wm.save_as_mainfile(filepath=path, compress=False, relative_remap=False)
        bpy.ops.wm.open_mainfile(filepath=path, use_scripts=False)
        scene = bpy.context.scene
        s = scene.card2strand
        obj = s.export_curves_obj
        assert obj.name == obj_name and s.source_mesh.name == cards_name
        np.testing.assert_allclose(_evaluated(obj), after + [.75, 0., 0.], atol=2.e-6)
        print("Reload:", audit_live(obj))
        scene.frame_set(2, subframe=.5)
        print("Subframe:", audit_live(obj))
        s.alembic_filepath = str(Path(directory) / "moving.abc")
        s.alembic_frame_start, s.alembic_frame_end = 1, 3
        assert bpy.ops.card2strand.export_alembic() == {"FINISHED"}
        assert scene.frame_current == 2 and abs(scene.frame_subframe - .5) < 1.e-6
        assert bpy.context.view_layer.objects.active == obj
        assert len(obj.modifiers) == 1
        # A failed re-bind must leave the original result, material and GN intact.
        sub = s.source_mesh.modifiers.new("New topology", "SUBSURF")
        sub.levels, sub.render_levels = 1, 2
        try:
            bpy.ops.card2strand.generate()
            raise AssertionError("Mismatched subdivision levels accepted.")
        except RuntimeError as exc:
            assert "render levels" in str(exc)
        assert s.export_curves_obj == obj
        sub.render_levels = 1
        bpy.context.view_layer.update()
        try:
            audit_live(obj)
            raise AssertionError("Changed topology was not detected.")
        except ValueError as exc:
            assert "topology" in str(exc)
        s.source_mesh.modifiers.remove(sub)
        scene.frame_set(1)
        s.fringe_layers = True
        s.fringe_height_mm = 240
        s.fringe_width_mm = 180
        s.sample_uv_colors = False
        assert bpy.ops.card2strand.generate() == {"FINISHED"}
        obj = s.export_curves_obj
        assert "hair_tone" in obj.data.attributes
        assert (_read(obj.data, "fringe_layer") >= 0).any()
        print("Fringe:", audit_live(obj))
        card2strand.unregister()
        scene.frame_set(3)
        print("Without add-on:", audit_live(obj))
    print("LIVE_INTEGRATION_OK")


if __name__ == "__main__":
    main()
