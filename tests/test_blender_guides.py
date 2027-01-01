"""Exercise editable guides, open colliders and repeatable material updates."""
from pathlib import Path
import sys
from unittest import SkipTest

try:
    import bpy
except ImportError:
    raise SkipTest("Run inside Blender") from None
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests.test_blender_integration import _create_double_shell_hair_object

import card2strand
from card2strand.blender_ops.guide_curves import read_guides
from card2strand.blender_ops.live_groom import _evaluated, audit_live


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    card2strand.register()
    scene = bpy.context.scene
    s = scene.card2strand
    s.source_mesh, s.texture_override = _create_double_shell_hair_object()
    center = bpy.data.objects.new("Head Frame", None)
    scene.collection.objects.link(center)
    center.location = (0., 0., 1.3)
    s.head_center_obj = center
    s.head_radius_mm = 100.
    s.n_strands = 320
    s.guide_mode = "OFF"
    assert bpy.ops.card2strand.generate() == {"FINISHED"}
    before = _evaluated(s.export_curves_obj)
    assert bpy.ops.card2strand.create_guides() == {"FINISHED"}
    guide = s.guide_object
    assert guide.hide_render and guide.type == 'CURVE'
    for spline in guide.data.splines:
        for i, p in enumerate(spline.points):
            p.co.x += .032 * (i/9)**2
    s.guide_strength = .85
    s.guide_radius_mm = 65
    assert bpy.ops.card2strand.generate() == {"FINISHED"}
    guided = _evaluated(s.export_curves_obj)
    assert (guided[:, -1, 0] - before[:, -1, 0]).mean() > .01
    np.testing.assert_allclose(guided[:, 0], before[:, 0], atol=1e-7)
    mesh = bpy.data.meshes.new("Open Panel")
    mesh.from_pydata([(-.22, -.116, 1.21), (.22, -.116, 1.21),
                      (.22, -.116, 1.09), (-.22, -.116, 1.09)], [], [(0, 1, 2, 3)])
    panel = bpy.data.objects.new("Open Panel", mesh)
    group = bpy.data.collections.new("Barriers")
    scene.collection.children.link(group)
    group.objects.link(panel)
    s.collision_collection = group
    # This test rotates the cards independently of the panel after binding.
    s.live_collision = False
    assert bpy.ops.card2strand.generate() == {"FINISHED"}
    hair = s.export_curves_obj
    p = _evaluated(hair)
    np.testing.assert_allclose(p[:, 0], before[:, 0], atol=1e-7)
    assert hair["c2s_avoided"] > 0 and p[p[..., 2] < 1.209, 1].max() < -.117
    print(audit_live(hair))
    assert bpy.ops.card2strand.intersections() == {"FINISHED"}
    assert "Open Panel 0 / 0 / 0" in s.last_status
    panel.location.z = .085
    bpy.context.view_layer.update()
    assert bpy.ops.card2strand.intersections() == {"FINISHED"}
    assert "Open Panel 0 / 0 / 0" not in s.last_status
    local = np.array(hair.matrix_world)
    assert np.allclose(local, np.eye(4))
    s.source_mesh.rotation_euler.z = .48
    bpy.context.view_layer.update()
    rot = np.array(s.source_mesh.matrix_world)[:3, :3]
    np.testing.assert_allclose(_evaluated(hair), p @ rot.T, atol=3e-6)

    def rgba():
        result = np.empty(len(hair.data.points)*4, np.float32)
        hair.data.attributes["hair_albedo"].data.foreach_get("color", result)
        return result.reshape(-1, 4)[:, :3]

    original = rgba()
    s.color_ev = -1.
    assert bpy.ops.card2strand.build_material() == {"FINISHED"}
    dimmed = rgba()
    # Values clipped at 1.0 are rederived from the ungraded source, too.
    valid = original < 1.
    np.testing.assert_allclose(dimmed[valid], original[valid]/2, atol=1e-6)
    assert bpy.ops.card2strand.build_material() == {"FINISHED"}
    np.testing.assert_array_equal(rgba(), dimmed)
    s.color_ev = 0.
    assert bpy.ops.card2strand.build_material() == {"FINISHED"}
    np.testing.assert_array_equal(rgba(), original)
    curve = bpy.data.curves.new("Brush", "CURVE")
    curve.dimensions = "3D"
    spline = curve.splines.new('BEZIER')
    spline.bezier_points.add(1)
    for i, knot in enumerate(spline.bezier_points):
        knot.co = (0., i, 0.)
        knot.handle_left_type = knot.handle_right_type = 'VECTOR'
    brush = bpy.data.objects.new("Brush", curve)
    scene.collection.objects.link(brush)
    brush.location = (1., 2., 3.)
    bpy.context.view_layer.update()
    path, = read_guides(brush, np.array(brush.location), np.eye(3))
    np.testing.assert_allclose(path[[0, -1]], [[0., 0., 0.], [0., 1., 0.]], atol=1e-6)
    print("GUIDE_INTEGRATION_OK")


if __name__ == "__main__":
    main()
