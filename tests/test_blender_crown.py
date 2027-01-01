"""Synthetic full head, rigid movement, saved GN and combined Alembic smoke test."""
from pathlib import Path
import sys
import tempfile
from unittest import SkipTest

try:
    import bpy
    from mathutils import Matrix
except ImportError:
    raise SkipTest("Requires Blender") from None

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests.test_core_regions import ribbons

import card2strand
from card2strand.blender_ops.live_groom import _evaluated, _read, audit_live


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    card2strand.register()
    scene = bpy.context.scene
    strips = ribbons()
    mesh = bpy.data.meshes.new("Ribbons")
    vertices = np.vstack([card.vertices for card in strips])
    faces = np.vstack([card.source_indices[card.faces] for card in strips])
    uv = np.vstack([card.uvs for card in strips])
    mesh.from_pydata(vertices.tolist(), [], faces.tolist())
    mesh.update()
    mesh.uv_layers.new(name="UVMap").uv.foreach_set("vector", uv[faces].astype("f").ravel())
    driver = bpy.data.objects.new("Cards", mesh)
    center = bpy.data.objects.new("Anchor", None)
    for obj in (driver, center):
        scene.collection.objects.link(obj)
    s = scene.card2strand
    s.source_mesh = driver
    s.head_center_obj = center
    s.n_strands = 1000
    s.crown_ratio = .2
    scene.frame_set(1)
    assert bpy.ops.card2strand.generate() == {"FINISHED"}
    obj = s.export_curves_obj
    assert len(obj.data.curves) == 1200 and obj["c2s_crown"] == 200
    np.testing.assert_array_equal(_read(obj.data, "hair_region")[1000:], 4)
    np.testing.assert_array_equal(_read(obj.data, "card_id")[1000:], -1)
    original = _evaluated(obj)
    driver.keyframe_insert(data_path="location", frame=1)
    driver.keyframe_insert(data_path="rotation_euler", frame=1)
    motion = Matrix.Translation((.3, -.2, 1.)) @ Matrix.Rotation(.53, 4, "X")
    driver.matrix_world = motion
    driver.keyframe_insert(data_path="location", frame=3)
    driver.keyframe_insert(data_path="rotation_euler", frame=3)
    scene.frame_set(3)
    expected = original @ np.array(motion.to_3x3()).T + np.array(motion.translation)
    np.testing.assert_allclose(_evaluated(obj), expected, atol=3.e-6)
    print(audit_live(obj))
    with tempfile.TemporaryDirectory() as directory:
        path = str(Path(directory) / "head.blend")
        bpy.ops.wm.save_as_mainfile(filepath=path, compress=False, relative_remap=False)
        bpy.ops.wm.open_mainfile(filepath=path, use_scripts=False)
        scene = bpy.context.scene
        s = scene.card2strand
        obj = s.export_curves_obj
        np.testing.assert_allclose(_evaluated(obj), expected, atol=3.e-6)
        s.alembic_filepath = str(Path(directory) / "head.abc")
        s.alembic_frame_end = 3
        assert bpy.ops.card2strand.export_alembic() == {"FINISHED"}
        scene.frame_set(1)
        s.generate_crown = False
        s.density_back, s.density_front, s.density_side = 0, 100, 0
        assert bpy.ops.card2strand.generate() == {"FINISHED"}
        obj = s.export_curves_obj
        assert len(obj.data.curves) == 1000 and "crown_coord" not in obj.data.attributes
        np.testing.assert_array_equal(_read(obj.data, "hair_region"), 1)
        card2strand.unregister()
    print("CROWN_INTEGRATION_OK")


if __name__ == "__main__":
    main()
