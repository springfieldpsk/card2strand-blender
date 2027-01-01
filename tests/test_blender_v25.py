"""Card2Strand 2.5 regressions using synthetic, two-material hair cards."""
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
from card2strand.blender_ops.clearance import Envelope
from card2strand.blender_ops.curves_builder import braid_of
from card2strand.blender_ops.live_groom import _evaluated, _read, audit_live
from card2strand.blender_ops.mesh_extract import extract_hair_mesh_world, extract_simple_mesh_world


def setup():
    scene = bpy.context.scene
    strips = ribbons()
    mesh = bpy.data.meshes.new("Two-tone cards")
    vertices = np.vstack([c.vertices for c in strips])
    faces = np.vstack([c.source_indices[c.faces] for c in strips])
    uv = np.vstack([c.uvs for c in strips])
    # A blue band over the temples, separate from the main ribbons.
    angle = np.repeat(np.linspace(-1.55, 1.55, 41), 2)
    side = np.arange(len(angle)) % 2
    band = np.column_stack([.101*np.sin(angle), .012*side-.006, .03+.101*np.cos(angle)])
    indices = len(vertices) + np.arange(0, len(band)-2, 2)[:, None]
    faces = np.vstack([faces, indices + [0, 2, 1], indices + [1, 2, 3]])
    vertices = np.vstack([vertices, band])
    uv = np.vstack([uv, np.column_stack([side, .5+angle/3.1])])
    mesh.from_pydata(vertices.tolist(), [], faces.tolist())
    mesh.update()
    mesh.uv_layers.new(name="UVMap").uv.foreach_set("vector", uv[faces].astype("f").ravel())
    for name, rgb in (("Red", (1., 0., 0.)), ("Blue", (0., 0., 1.))):
        image = bpy.data.images.new(name, width=4, height=4, float_buffer=True)
        image.pixels.foreach_set(np.tile(np.array((*rgb, 1.), "f"), 16))
        material = bpy.data.materials.new(name)
        if material.node_tree is None:
            material.use_nodes = True
        tree = material.node_tree
        tex = tree.nodes.new("ShaderNodeTexImage")
        tex.image = image
        bsdf = next(node for node in tree.nodes if node.type == "BSDF_PRINCIPLED")
        tree.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        mesh.materials.append(material)
    # Each ribbon belongs to one slot. Use the original vertex indices to
    # identify a curve's source independently of the generated card IDs.
    slots = np.zeros(len(vertices), np.int32)
    for strip in strips:
        slots[strip.source_indices] = int(strip.vertices[:, 0].mean() < -.01)
    slots[-len(band):] = 1
    mesh.polygons.foreach_set("material_index", slots[faces[:, 0]])
    mesh.update()
    source = bpy.data.objects.new("Cards", mesh)
    center = bpy.data.objects.new("Head", None)
    path = bpy.data.curves.new("Guide", "CURVE")
    path.dimensions = "3D"
    spline = path.splines.new("POLY")
    spline.points.add(1)
    spline.points[0].co = (-.115, 0., .08, 1.)
    spline.points[1].co = (-.115, 0., -.12, 1.)
    guide = bpy.data.objects.new("Braid guide", path)
    for obj in (source, center, guide):
        scene.collection.objects.link(obj)
    s = scene.card2strand
    s.source_mesh = source
    s.head_center_obj = center
    s.n_strands = 768
    s.sample_uv_colors = True
    s.texture_override = None
    s.braid_mode = "CURVE"
    s.braid_object = guide
    s.braid_strands = 90
    return s, slots


def generate(s):
    bpy.context.view_layer.update()
    assert bpy.ops.card2strand.generate() == {"FINISHED"}
    obj = s.export_curves_obj
    assert obj["c2s_crown"] > 0 and braid_of(obj) is not None
    return obj


def colors(obj):
    rgba = np.empty((len(obj.data.points), 4), np.float32)
    obj.data.attributes["hair_color"].data.foreach_get("color", rgba.ravel())
    return rgba.reshape(len(obj.data.curves), -1, 4)[..., :3]


def check_slots(s, slots):
    obj = generate(s)
    roots = _read(obj.data, "edge_a").reshape(-1, obj["c2s_steps"])[:s.n_strands, 0]
    rgb = colors(obj)[:s.n_strands]
    for slot, channel in ((0, 0), (1, 2)):
        samples = rgb[slots[roots] == slot]
        assert len(samples) and np.all(samples[..., channel] > 0.)
        np.testing.assert_array_equal(np.delete(samples, channel, axis=2), 0.)
    # The guide follows the blue side. Both sides must also reach the crown.
    braid = colors(braid_of(obj))
    assert np.all(braid[..., 2] > braid[..., 0])
    crown = colors(obj)[s.n_strands:][_read(obj.data, "crown_bridge")[s.n_strands:] == 0]
    assert (crown[..., 0] > crown[..., 2]).any() and (crown[..., 2] > crown[..., 0]).any()
    s.braid_mode = "AUTO"
    s.crown_color_match = 1.
    braid = colors(braid_of(generate(s)))
    assert np.all(braid[..., 2] > 0.) and not braid[..., :2].any()
    s.texture_override = bpy.data.images["Red"]
    obj = generate(s)
    for target in (obj, braid_of(obj)):
        rgb = colors(target)
        assert np.all(rgb[..., 0] > 0.) and not rgb[..., 1:].any()
    s.texture_override = None
    s.braid_mode = "CURVE"
    s.property_unset("crown_color_match")
    print("[OK] Material slots, crown, guide, automatic band and texture override")


def check_mirror(s):
    s.source_mesh.scale = (-1., 1., 1.)
    obj = generate(s)
    mesh = extract_hair_mesh_world(s.source_mesh)
    a, b, c = mesh["vertices"][mesh["faces"]].transpose(1, 0, 2)
    normals = mesh["normals"][mesh["faces"]].mean(1)
    assert np.all((np.cross(b-a, c-a) * normals).sum(1) > 0.)
    report = audit_live(obj)
    assert "0 folds" in report and float(report.split()[2]) < .005, report
    print("[OK] Mirrored cards", report)
    s.source_mesh.scale = (1., 1., 1.)


def paths_and_radii(obj):
    start = obj.get("c2s_main", 0)
    return _evaluated(obj)[start:], _read(obj.data, "radius").reshape(-1, obj["c2s_steps"])[start:]


def grazing_patch(obj, normal):
    # Support plane just beyond the outermost knot. No segment crosses it.
    points, radii = paths_and_radii(obj)
    i, j = np.unravel_index((points @ normal).argmax(), radii.shape)
    center = points[i, j] + .4 * radii[i, j] * normal
    u = np.array([0., .001, 0.])
    v = np.cross(normal, u)
    return [center-u-v, center+u-v, center+u+v, center-u+v]


def check_clearance(s):
    s.crown_softness = s.temple_sweep = s.crown_blend = 0.
    obj = generate(s)
    vertices = grazing_patch(obj, np.array([0., 0., 1.]))
    vertices += grazing_patch(braid_of(obj), np.array([-1., 0., 0.]))
    mesh = bpy.data.meshes.new("Grazing panels")
    mesh.from_pydata(vertices, [], [(0, 1, 2, 3), (4, 5, 6, 7)])
    mesh.update()
    panel = bpy.data.objects.new("Panels", mesh)
    group = bpy.data.collections.new("Colliders")
    bpy.context.scene.collection.children.link(group)
    group.objects.link(panel)
    bpy.context.view_layer.update()
    envelope = Envelope([extract_simple_mesh_world(panel)])
    for target in (obj, braid_of(obj)):
        p, r = paths_and_radii(target)
        assert not envelope.crossings(p).any()
        assert envelope.grazing(p, r * .5).any()
    s.collision_collection = group
    obj = generate(s)
    for target in (obj, braid_of(obj)):
        p, r = paths_and_radii(target)
        assert not envelope.grazing(p, r, margin=.00015).any()
        audit_live(target)
    s.collision_collection = None
    for prop in ("crown_softness", "temple_sweep", "crown_blend"):
        s.property_unset(prop)
    print("[OK] Crown and braid clearance, 0 grazing hits")


def check_sparse_queries():
    # With a disjoint pair of triangles, the mesh AABB contains empty space.
    tri = np.array([[0., 0., 0.], [.1, 0., 0.], [0., .1, 0.]])
    env = Envelope([(np.vstack((tri, tri+1.)), np.arange(6).reshape(2, 3))])
    rng = np.random.default_rng(32)
    paths = rng.uniform(-.01, 1.01, (900, 16, 3))
    paths[:450] = paths[:450, :1] + .001*rng.normal(size=(450, 16, 3))
    paths[:20, :2] = [[.025, .025, -.001], [.025, .025, .003]]
    radii = np.full(paths.shape[:2], .0001)
    expected = np.concatenate([env.grazing(p, w) for p, w in
                               zip(np.split(paths, 9), np.split(radii, 9))])
    np.testing.assert_array_equal(env.grazing(paths, radii), expected)
    assert env._occupied is not None and expected[:20].all()
    direction = env.nearest_escape(paths[:1, :2], radii[:1, :2])
    np.testing.assert_allclose(direction, [[0., 0., 1.]], atol=1.e-5)
    active = np.zeros((2, 16), bool)
    active[0, [1, 12]] = True
    normals = env.surface_normals(paths[:2], mask=active)
    np.testing.assert_array_equal(normals[active], env.surface_normals(paths[:2][active]))
    assert not normals[1].any()


def check_light(s):
    sun = bpy.data.objects.new("Window", bpy.data.lights.new("Window", "SUN"))
    bpy.context.scene.collection.objects.link(sun)
    sun.rotation_euler.y = np.pi / 2
    ref_obj = bpy.data.objects.new("Window position", None)
    bpy.context.scene.collection.objects.link(ref_obj)
    ref_obj.location = (0., -3., 4.)
    bpy.context.view_layer.update()
    for ref, expected in ((sun, (1., 0., 0.)), (ref_obj, (0., -.6, .8)), (None, (-.28, -.743, .603))):
        s.window_light_obj = ref
        assert bpy.ops.card2strand.build_material() == {"FINISHED"}
        obj = s.export_curves_obj
        for target in (obj, braid_of(obj)):
            nodes = target.data.materials[0].node_tree.nodes
            value = nodes["Silk • Key + view"].inputs[1].default_value
            if ref is None:
                np.testing.assert_array_equal(value[:], np.array(expected, "f"))
            else:
                np.testing.assert_allclose(value[:], expected, atol=1.e-6)
    print("[OK] Rotated SUN, positional reference and exact default window direction")


def check_reload(s):
    s.crown_color_match = s.crown_part_depth = s.braid_taper_stagger = 0.
    obj = generate(s)
    braid = braid_of(obj)
    median = np.median(colors(obj)[:s.n_strands:8], axis=(0, 1))
    tone = _read(braid.data, "hair_tone").reshape(-1, braid["c2s_steps"])
    np.testing.assert_allclose(colors(braid), median * tone[..., None], atol=1.e-6)
    saved = {target.name: _evaluated(target) for target in (obj, braid_of(obj))}
    with tempfile.TemporaryDirectory() as folder:
        path = str(Path(folder) / "zero-controls.blend")
        bpy.ops.wm.save_as_mainfile(filepath=path, compress=False, relative_remap=False)
        card2strand.unregister()
        bpy.ops.wm.open_mainfile(filepath=path, use_scripts=False)
        assert not hasattr(bpy.types.Scene, "card2strand")
        for name, expected in saved.items():
            target = bpy.data.objects[name]
            np.testing.assert_allclose(_evaluated(target), expected, atol=1.e-6)
            print("[OK] Reload without add-on", name, audit_live(target))


if __name__ == "__main__":
    bpy.ops.wm.read_factory_settings(use_empty=True)
    card2strand.register()
    settings, vertex_slots = setup()
    check_slots(settings, vertex_slots)
    check_mirror(settings)
    check_sparse_queries()
    check_clearance(settings)
    check_light(settings)
    check_reload(settings)
    print("V25_INTEGRATION_OK")
