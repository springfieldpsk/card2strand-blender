"""Blender 5.3.1 regression tests for native animation, export and audits."""
from pathlib import Path
import sys
import tempfile
from unittest import SkipTest

try:
    import bpy
except ImportError:
    raise SkipTest("Run inside Blender") from None

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests.test_core_algorithm import _make_strip_card

import card2strand
from card2strand.blender_ops import export_curves_to_alembic
from card2strand.blender_ops.clearance import intersection_counts
from card2strand.blender_ops.curves_builder import braid_of
from card2strand.blender_ops.live_groom import _evaluated, _read, audit_live
from card2strand.blender_ops.surface_follow import set_live_collision_enabled


def link(name, data, collection=None):
    obj = bpy.data.objects.new(name, data)
    (collection or bpy.context.scene.collection).objects.link(obj)
    return obj


def strip():
    v, faces, uv = _make_strip_card(0., -.09, .08, .26, .04, nx=5, ny=33)
    mesh = bpy.data.meshes.new("Hanging strip")
    mesh.from_pydata(v.tolist(), [], faces.tolist())
    mesh.update()
    mesh.uv_layers.new(name="UV").uv.foreach_set("vector", uv[faces].ravel())
    return link(mesh.name, mesh), v[2::5].copy()


def generate(s, name):
    s.output_name = name
    assert bpy.ops.card2strand.generate() == {"FINISHED"}, s.last_status
    return s.export_curves_obj


def crossings(points, bundles):
    plies = [points[bundles == i].mean(0) for i in range(3)]
    sequences = []
    for i in range(3):
        events = []
        for other in ((i+1) % 3, (i+2) % 3):
            delta = plies[i] - plies[other]
            hits = np.flatnonzero(np.diff(np.sign(delta[:, 0])))
            events.extend((j, other, np.sign(delta[j, 1])) for j in hits)
        sequence = [(other, sign) for _, other, sign in sorted(events)]
        assert len(sequence) > 12 and np.all(np.diff([sign for _, sign in sequence]) != 0), sequence
        sequences.append(sequence)
    return sequences


def surface_braid(scene, s):
    card, guide = strip()
    card.shape_key_add(name="Basis")
    bend = card.shape_key_add(name="Bend")
    t = np.linspace(0., 1., len(guide))
    motion = -.045*t*t*(3.-2.*t)
    for i, point in enumerate(bend.data):
        point.co.y += motion[i//5]
    for f, value in ((1, 0.), (5, 1.)):
        bend.value = value
        bend.keyframe_insert(data_path="value", frame=f)
    scene.frame_set(1)
    path = bpy.data.curves.new("Hanging guide", "CURVE")
    path.dimensions = "3D"
    spline = path.splines.new("POLY")
    spline.points.add(len(guide)-1)
    guide[:, 1] -= .002
    for point, co in zip(spline.points, guide):
        point.co = (*co, 1.)
    s.source_mesh = card
    s.braid_object = link(path.name, path)
    s.braid_mode = "CURVE"
    s.braid_bind_mode = "SURFACE"
    s.braid_strands = 240
    s.braid_width = .12
    s.braid_pitch = .55
    parent = generate(s, "Bending hair")
    child = braid_of(parent)
    assert child["c2s_braid_bind"] == "SURFACE"
    assert {"is_crown", "crown_coord"}.isdisjoint(child.data.attributes.keys())
    assert set(_read(child.data, "braid_path")) == {0}
    bundles = _read(child.data, "bundle_id")
    rest = _evaluated(child)
    np.testing.assert_array_equal(rest, _read(child.data, "position", 3).reshape(rest.shape))
    assert "0 folds" in audit_live(child)
    scene.frame_set(5)
    bent = _evaluated(child)
    assert "0 folds" in audit_live(child)
    assert crossings(rest, bundles) == crossings(bent, bundles)
    # Compare centreline motion at every sample, allowing for end staggering.
    expected = np.interp(-rest.mean(0)[:, 2], -guide[:, 2], motion)
    delta = (bent-rest).mean(0)
    np.testing.assert_allclose(delta[:, 1], expected, atol=.0005)
    assert abs(delta[-1, 1] + .045) < .0005
    card.location.x += .05
    bpy.context.view_layer.update()
    np.testing.assert_allclose(_evaluated(child), bent + [.05, 0., 0.], atol=1.e-6)
    assert "0 folds" in audit_live(child)
    card.location.x -= .05
    bpy.context.view_layer.update()
    print(f"[OK] Braid tip {delta[-1, 1]*1000:.3f} mm, alternating plies, {audit_live(child)}")
    return parent, child


def shoulder(scene, s):
    collection = bpy.data.collections.new("Garment")
    scene.collection.children.link(collection)
    mesh = bpy.data.meshes.new("Shoulder")
    mesh.from_pydata([(x, -.060 + .72*(z+.08), z) for z in (-.075, -.22)
                      for x in (-.20, .20)], [], [(0, 1, 3, 2)])
    mesh.update()
    panel = link(mesh.name, mesh, collection)
    for f, y in ((1, .20), (5, 0.)):
        panel.location.y = y
        panel.keyframe_insert(data_path="location", frame=f)
    s.collision_collection = collection
    s.source_mesh, _ = strip()
    s.braid_mode = "OFF"
    scene.frame_set(1)


def hits(s, hair):
    counts = intersection_counts(s, _evaluated(hair), hair["c2s_main"])
    return counts["Shoulder"][0]


def live_collision(scene, s):
    assert s.live_collision and s.live_collision_viewport
    hair = generate(s, "Live hair")
    assert hits(s, hair) == 0
    _, error, shortest = audit_live(hair, metrics=True)
    assert error < .005 and shortest >= .01
    rest = _evaluated(hair)
    scene.frame_set(5)
    set_live_collision_enabled(hair, False)
    uncorrected = _evaluated(hair)
    before = hits(s, hair)
    set_live_collision_enabled(hair, True)
    corrected = _evaluated(hair)
    after = hits(s, hair)
    assert before >= s.n_strands//2 and after <= .1*before, (before, after)
    np.testing.assert_array_equal(rest[:, 0], corrected[:, 0])
    np.testing.assert_array_equal(uncorrected[:, 0], corrected[:, 0])
    assert "0 folds" in audit_live(hair)
    print(f"[OK] F5 crossings {before} -> {after}, root drift 0.0000 mm, {audit_live(hair)}")
    scene.frame_set(1)
    s.live_collision_viewport = False
    render_only = generate(s, "Render collision")
    scene.frame_set(5)
    np.testing.assert_array_equal(_evaluated(render_only), uncorrected)
    return hair, render_only


def shoulder_drape(s):
    s.live_collision = False
    tips = []
    for strength in (0., .75):
        s.shoulder_drape = strength
        hair = generate(s, "Drape")
        assert "c2s_live_col_socket" not in hair and hits(s, hair) == 0
        tips.append(_evaluated(hair)[:, -1].mean(0))
    _, less_flare, lift = 1000*(tips[1] - tips[0])
    assert lift > 0. and less_flare > 0.
    # The live pass must never leak into the baked bind correction.
    baked = _evaluated(hair)
    s.live_collision = s.live_collision_viewport = True
    live = generate(s, "Drape")
    set_live_collision_enabled(live, False)
    np.testing.assert_array_equal(_evaluated(live), baked)
    print(f"[OK] Shoulder lift {lift:.3f} mm, flare reduced {less_flare:.3f} mm")


def range_audits(scene, s, parent, render_only):
    scene.frame_set(2, subframe=.5)
    s.audit_frame_range = True
    s.audit_samples = 4
    for obj, op, expected in (
        (parent, bpy.ops.card2strand.audit, "Braid worst F"),
        (parent, bpy.ops.card2strand.intersections, "Separate Braid"),
        (render_only, bpy.ops.card2strand.intersections, "(@F5)"),
    ):
        s.export_curves_obj = obj
        assert op() == {"FINISHED"}
        assert "F1..5 (4f) | worst" in s.last_status and expected in s.last_status, s.last_status
        assert scene.frame_current == 2 and abs(scene.frame_subframe-.5) < 1.e-6
    s.export_curves_obj = parent
    mod = braid_of(parent).modifiers["Hair • Surface Follow"]
    mod.show_viewport = False
    try:
        bpy.ops.card2strand.audit()
        raise AssertionError("Disabled braid modifier passed the range audit")
    except RuntimeError as exc:
        assert "F1: Enable Hair" in str(exc), exc
        assert scene.frame_current == 2 and abs(scene.frame_subframe-.5) < 1.e-6
    finally:
        mod.show_viewport = True
    print("[OK] Range audits restored frame 2 + 0.5")


def reload_and_export(scene, braid, hair, render_only):
    names = [o.name for o in (braid, hair, render_only)]
    samples = {}
    for f in range(1, 6):
        scene.frame_set(f)
        samples[f] = [_evaluated(o) for o in (braid, hair, render_only)]
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp)/"animation.blend")
        bpy.ops.wm.save_as_mainfile(filepath=path, compress=False, relative_remap=False)
        card2strand.unregister()
        bpy.ops.wm.open_mainfile(filepath=path, use_scripts=False)
        assert not hasattr(bpy.context.scene, "card2strand")
        braid, hair, render_only = [bpy.data.objects[name] for name in names]
        for f, original in samples.items():
            bpy.context.scene.frame_set(f)
            for obj, expected in zip((braid, hair, render_only), original):
                np.testing.assert_array_equal(_evaluated(obj), expected)
        print("[OK] Native unregistered reload identical on all five frames")
        for obj in (hair, render_only):
            report = export_curves_to_alembic(obj, Path(tmp)/(obj.name+".abc"),
                                              frame_start=1, frame_end=5, verify_roundtrip=True)
            assert report["verify"]["checked_frames"] == [1, 3, 5]
            assert report["verify"]["max_pos_err_m"] == 0.
            np.testing.assert_array_equal(_evaluated(render_only), samples[5][2])
            print("[OK]", obj.name, report["verify"])
        # Check every render-only archive sample against the live viewport.
        existing = set(bpy.data.objects)
        try:
            bpy.ops.wm.alembic_import(
                filepath=report["filepath"], as_background_job=False, set_frame_range=False
            )
            imported, = [o for o in bpy.data.objects if o not in existing and o.type == "CURVES"]
            for f in range(1, 6):
                bpy.context.scene.frame_set(f)
                np.testing.assert_array_equal(_evaluated(imported), samples[f][1])
        finally:
            # Release the open Alembic cache before TemporaryDirectory cleanup on Windows.
            bpy.ops.wm.read_factory_settings(use_empty=True)
        print("[OK] Render-only Alembic matches live collision exactly at F1..5")


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    card2strand.register()
    scene = bpy.context.scene
    scene.frame_start, scene.frame_end = 1, 5
    s = scene.card2strand
    s.head_center_obj = link("Head frame", None)
    s.head_radius_mm = 100.
    s.n_strands = 320
    s.points_per_strand = 36
    s.deduplicate_inner_shells = False
    s.create_material = False
    parent, braid = surface_braid(scene, s)
    shoulder(scene, s)
    hair, render_only = live_collision(scene, s)
    shoulder_drape(s)
    range_audits(scene, s, parent, render_only)
    reload_and_export(scene, braid, hair, render_only)
    print("ANIMATION_INTEGRATION_OK")


if __name__ == "__main__":
    main()
