"""Independent braid, motion, material update and re-generation in Blender."""
from pathlib import Path
import sys
import tempfile
from unittest import SkipTest

try:
    import bpy
except ImportError:
    raise SkipTest("Requires Blender") from None

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests.test_core_regions import ribbons

import card2strand
from card2strand.blender_ops.curves_builder import braid_of
from card2strand.blender_ops.live_groom import _evaluated, _read


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    card2strand.register()
    scene = bpy.context.scene
    s = scene.card2strand
    strips = ribbons()
    mesh = bpy.data.meshes.new("Cap")
    xyz = np.vstack([card.vertices for card in strips])
    f = np.vstack([card.source_indices[card.faces] for card in strips])
    uv = np.vstack([card.uvs for card in strips])
    mesh.from_pydata(xyz.tolist(), [], f.tolist())
    mesh.update()
    mesh.uv_layers.new(name="UV").uv.foreach_set("vector", uv[f].astype("f").ravel())
    driver = bpy.data.objects.new("Source", mesh)
    center = bpy.data.objects.new("Center", None)
    path = bpy.data.curves.new("Paths", "CURVE")
    path.dimensions = "3D"
    for side in (-1, 1):
        spline = path.splines.new("POLY")
        spline.points.add(10)
        for point, t in zip(spline.points, np.linspace(0,1,11)):
            point.co = (.11*side,-.055+.10*t,.08-.19*t,1.)
    brush = bpy.data.objects.new("Custom paths",path)
    for obj in (driver, center, brush):
        scene.collection.objects.link(obj)
        obj.location = (.6,.8,1.2)
        obj.rotation_euler.z = .82
    s.source_mesh = driver
    s.head_center_obj = center
    s.n_strands = 768
    s.braid_mode = 'CURVE'
    s.braid_object = brush
    s.braid_strands = 99
    bpy.context.view_layer.update()
    assert bpy.ops.card2strand.generate() == {'FINISHED'}
    parent = s.export_curves_obj
    child = braid_of(parent)
    assert child is not None and len(child.data.curves) == 198
    assert child.data.materials[0] != parent.data.materials[0]
    assert parent['c2s_bridge'] > 0
    assert parent['c2s_braid'] == 198 and child['c2s_plait'] == 2
    assert set(_read(child.data, "bundle_id")) == set(range(6))
    assert bpy.ops.card2strand.audit() == {'FINISHED'}
    original = _evaluated(child)
    np.testing.assert_allclose(original[:99,0].mean(0), np.array(brush.matrix_world @
                               spline_vector(path.splines[0].points[0])), atol=.002)
    assert bpy.ops.card2strand.build_material() == {'FINISHED'}
    assert len(child.data.materials) == 1
    with tempfile.TemporaryDirectory() as folder:
        loc = str(Path(folder)/"braid.blend")
        bpy.ops.wm.save_as_mainfile(filepath=loc,compress=False,relative_remap=False)
        bpy.ops.wm.open_mainfile(filepath=loc,use_scripts=False)
        s = bpy.context.scene.card2strand
        parent = s.export_curves_obj
        child = braid_of(parent)
        np.testing.assert_allclose(_evaluated(child),original,atol=1.e-6)
        s.export_curves_obj = child
        s.alembic_filepath = str(Path(folder)/"braid.abc")
        s.alembic_frame_end = 2
        s.alembic_verify = True
        assert bpy.ops.card2strand.export_alembic() == {'FINISHED'}
        s.export_curves_obj = parent
        s.source_mesh.location.z += .25
        bpy.context.view_layer.update()
        np.testing.assert_allclose(_evaluated(child),original+[0.,0.,.25],atol=2.e-6)
        s.source_mesh.location.z -= .25
        bpy.context.view_layer.update()
        assert bpy.ops.card2strand.generate() == {'FINISHED'}
        np.testing.assert_allclose(_evaluated(braid_of(s.export_curves_obj)),original,atol=1.e-6)
        s.braid_mode = 'OFF'
        assert bpy.ops.card2strand.generate() == {'FINISHED'}
        assert not any(obj.get("c2s_plait") for obj in bpy.data.objects)
        assert sum(bool(o.get("c2s_generated")) for o in bpy.data.objects) == 1
    card2strand.unregister()
    print("BRAID_INTEGRATION_OK")


def spline_vector(point):
    return point.co.to_3d()


if __name__ == "__main__":
    main()
