"""Procedural 2.7 regressions. Run in a fresh background Blender with autoexec off."""
from pathlib import Path
import sys
import tempfile
import time
from unittest import SkipTest
from unittest.mock import patch

try:
    import bpy
except ImportError:
    raise SkipTest("Requires Blender") from None

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests.test_core_archetypes import Groom, R, T, xyz

import card2strand
from card2strand.blender_ops import live_groom
from card2strand.blender_ops.curves_builder import braid_of
from card2strand.blender_ops.live_groom import _evaluated, _prescreen_volume, _read, audit_live
from card2strand.core.regions import ACCENT

BLACK, RED = (.02, .02, .02), (.75, .06, .05)


def material(name, rgb):
    image = bpy.data.images.new(name, width=4, height=4, float_buffer=True)
    image.pixels.foreach_set(np.tile(np.array((*rgb, 1.), 'f'), 16))
    image.pack()
    mat = bpy.data.materials.new(name)
    if mat.node_tree is None:
        mat.use_nodes = True
    tree = mat.node_tree
    tex = tree.nodes.new("ShaderNodeTexImage")
    tex.image = image
    bsdf = next(node for node in tree.nodes if node.type == "BSDF_PRINCIPLED")
    tree.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    return mat


def source_mesh(name, cards, palette):
    # Orient each independent panel outwards before Blender computes normals.
    faces = []
    for card in cards:
        a, b, c = card.vertices[card.faces].transpose(1, 0, 2)
        indices = card.source_indices[card.faces]
        if np.sum(np.cross(b-a, c-a) * (a+b+c)) < 0.:
            indices = indices[:, ::-1]
        faces.append(indices)
    faces = np.vstack(faces)
    vertices = np.vstack([card.vertices for card in cards])
    uv = np.vstack([card.uvs for card in cards])
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices.tolist(), [], faces.tolist())
    mesh.update()
    mesh.uv_layers.new(name="UVMap").uv.foreach_set("vector", uv[faces].astype('f').ravel())
    if palette:
        for i, rgb in enumerate(palette):
            mesh.materials.append(material(f"{name} {i}", rgb))
        slots = np.repeat([c.material_index for c in cards], [len(c.faces) for c in cards])
        mesh.polygons.foreach_set("material_index", slots.astype(np.int32))
    mesh.update()
    source = bpy.data.objects.new(name + " Cards", mesh)
    bpy.context.scene.collection.objects.link(source)
    return source


def generate(name, groom, *, scale=(1., 1., 1.), palette=(), count=768, **options):
    s = bpy.context.scene.card2strand
    source = source_mesh(name, groom.cards, palette)
    source.scale = scale
    s.source_mesh = source
    s.output_name = name
    s.n_strands, s.points_per_strand = count, 28
    s.min_lock_length_mm = 20. * abs(scale[0])
    s.sample_uv_colors = bool(palette)
    s.braid_strands = 90
    for key, value in options.items():
        setattr(s, key, value)
    bpy.context.view_layer.update()
    start = time.perf_counter()
    result = bpy.ops.card2strand.generate()
    elapsed = time.perf_counter() - start
    for key in options:
        s.property_unset(key)
    assert result == {"FINISHED"}, s.last_status
    obj = s.export_curves_obj
    assert obj["c2s_main"] == count and obj["c2s_steps"] == 28
    report = audit_live(obj)
    assert "0 folds" in report, report
    print(f"[OK] {name} {elapsed:.4f}s | {report}")
    return obj, elapsed


def root_indices(obj):
    return _read(obj.data, "edge_a").reshape(-1, obj["c2s_steps"])[:obj["c2s_main"], 0]


def colors(obj, attr):
    rgba = np.empty((len(obj.data.points), 4), 'f')
    obj.data.attributes[attr].data.foreach_get("color", rgba.ravel())
    return rgba.reshape(len(obj.data.curves), -1, 4)[..., :3]


def check_twins():
    g = Groom()
    g.fringe()
    for side in (-1, 1):
        g.lock(xyz(side*(.95+.82*np.sin(2.4*T)), .2+.14*T, .4-1.21*T), xyz(0., .23+.21*T, 0.))
    obj, _ = generate("Twin tails", g)
    selected = _read(obj.data, "tail_group") == 1
    assert obj["c2s_tail"] == selected.sum() > 0
    roots = _evaluated(obj)[selected, 0, 0]
    assert roots.min() < -.8*R and roots.max() > .8*R


def check_short():
    g = Groom()
    for a in np.arange(12)*np.pi/6:
        rho = .39+.43*T
        g.lock(xyz(rho*np.cos(a), rho*np.sin(a), 1.15-.18*T),
               .16*np.array([-np.sin(a), np.cos(a), 0.]))
    tuft = g.lock(xyz(0., -.34*T**2, 1.32+.44*T), [.09, 0., 0.])
    obj, _ = generate("Spikes and ahoge", g, head_radius_mm=1000*R)
    assert obj["c2s_crown"] > 0 and obj["c2s_filtered_cards"] == 0
    roots = root_indices(obj)
    for card in g.cards[1:]:
        assert np.isin(roots, card.source_indices).any(), card.island_id
    p = _evaluated(obj)[:len(roots)][np.isin(roots, tuft.source_indices)]
    np.testing.assert_allclose(p[:, 0, 2], 1.32*R, atol=1.e-6)
    assert np.all(p[:, 0, 2] < p[:, -1, 2])
    assert np.all(np.linalg.norm(p[:, 0], axis=1) < np.linalg.norm(p[:, -1], axis=1))


def check_curls_and_blur():
    g = Groom()
    g.cards.clear()  # Isolate the ringlets so no scalp can mask a failed trace.
    t = np.linspace(0., 1., 65)
    a = 1.5*np.pi*t
    for x in (-.55, .55):
        g.lock(xyz(x+.37*np.cos(a), 1.+.37*np.sin(a), .14-.24*t),
               xyz(.08*np.cos(a), .08*np.sin(a), 0.))
    predicted = []

    def screen(base, shift, axes):
        _prescreen_volume(base, shift, axes)
        offset = sum(shift[..., i:i+1]*axes[i] for i in range(3))
        assert np.max(np.abs(offset)) > .0001
        predicted.append(live_groom._polish_volume(base, offset))

    with (patch.object(live_groom, "_prescreen_volume", screen),
          patch.object(live_groom, "_evaluated", wraps=_evaluated) as reads):
        obj, _ = generate("270 degree curls", g, guide_mode="OFF", tail_gather=0.,
                          rear_fill=0., tail_fullness=0., tail_curl=0.)
        # One volume read during bind and one from generate's independent audit.
        assert reads.call_count == 2, reads.call_count
    p = _evaluated(obj)
    error = np.max(np.abs(predicted[0]-p))
    assert error < 1.e-5, error
    print(f"[OK] GN blur parity, max error {error:.3g} m")
    x = np.sign(p[:, 0, 0:1])*.55*R
    angles = np.unwrap(np.arctan2(p[..., 1]-R, p[..., 0]-x), axis=1)
    assert np.median(angles[:, -1]-angles[:, 0]) > 1.35*np.pi


def check_volume_retries():
    g = Groom()
    g.curtains()
    verified = []

    def stress(base, shift, axes):
        # Force one impossible kink before screening, then a separate one
        # afterwards to exercise both Blender retries on real geometry.
        shift[0, 12, 0] = 10.
        _prescreen_volume(base, shift, axes)
        assert not shift[0].any() and shift[2:].any()
        verified.append(shift[2:].copy())
        shift[1, 12, 0] = 10.

    with (patch.object(live_groom, "_prescreen_volume", stress),
          patch.object(live_groom, "_evaluated", wraps=_evaluated) as reads):
        obj, _ = generate("Volume retries", g, count=128, guide_mode="OFF", tail_gather=0.,
                          rear_fill=0., tail_fullness=0., tail_curl=0.)
        assert reads.call_count == 4, reads.call_count  # initial, two retries, independent audit
    for i, key in enumerate(("lift", "drift", "ext")):
        shift = _read(obj.data, key).reshape(-1, obj["c2s_steps"])[:obj["c2s_main"]]
        assert not shift[:2].any()
        np.testing.assert_array_equal(shift[2:], verified[0][..., i])


def check_braids(binding):
    g = Groom()
    g.curtains()
    g.twin_bands()
    with patch.object(live_groom, "comb_dome", wraps=live_groom.comb_dome) as dome:
        obj, _ = generate(f"Twin braids {binding}", g, palette=(BLACK, RED), braid_mode="AUTO",
                          braid_bind_mode=binding, crown_color_match=.85)
        assert dome.call_args.kwargs["band"] is None
    braid = braid_of(obj)
    assert braid.name.endswith("• Braid") and braid["c2s_plait"] == 2
    assert "0 folds" in audit_live(braid)
    global_rgb = np.median(colors(obj, "hair_color")[:obj["c2s_main"]:8], axis=(0, 1))
    rgb = colors(braid, "hair_color")
    tone = _read(braid.data, "hair_tone").reshape(rgb.shape[:2])
    left = _evaluated(braid)[:, 0, 0] < 0.
    assert left.sum() == 90 and (~left).sum() == 90
    for selected, local in ((left, BLACK), (~left, RED)):
        expected = global_rgb*.15 + np.array(local)*.85
        np.testing.assert_allclose(rgb[selected], tone[selected, :, None]*expected, atol=1.e-6)


def check_pigment():
    g = Groom()
    g.curtains()
    accent = g.lock(xyz(.65, -.84, 1.02-1.7*T), [.16, 0., 0.], slot=1)
    obj, _ = generate("Black and red", g, palette=(BLACK, RED))
    red = np.isin(root_indices(obj), accent.source_indices)
    rgb = colors(obj, "hair_albedo")[:len(red)]
    reserve = _read(obj.data, "hair_region")[:len(red)] == ACCENT
    assert reserve.any() and red[reserve].all() and (~red).any()
    assert rgb[~red].mean() <= .04
    assert rgb[red, :, 0].mean() > .5 and rgb[red, :, 1:].max() < .1


def check_scale_and_preview():
    g = Groom()
    g.curtains()
    for scale in ((.1, .1, .1), (10., 10., 10.), (-1., 1., 1.)):
        obj, _ = generate(f"Scale {scale[0]}", g, scale=scale)
        assert obj["c2s_crown"] > 0
        assert abs(obj["c2s_radius_mm"] / (1000*R*abs(scale[0])) - 1.) < .05
    obj, elapsed = generate("5k preview", g, count=5000)
    assert obj["c2s_crown"] > 0
    assert elapsed < 1., elapsed


def check_reload():
    saved = {obj.name: _evaluated(obj) for obj in bpy.context.scene.objects if obj.get("c2s_socket")}
    with tempfile.TemporaryDirectory() as folder:
        path = str(Path(folder) / "archetypes.blend")
        bpy.ops.wm.save_as_mainfile(filepath=path, compress=False, relative_remap=False)
        card2strand.unregister()
        bpy.ops.wm.open_mainfile(filepath=path, use_scripts=False)
        assert not hasattr(bpy.types.Scene, "card2strand")
        for name, expected in saved.items():
            target = bpy.data.objects[name]
            np.testing.assert_allclose(_evaluated(target), expected, atol=1.e-6, rtol=0.)
            assert "0 folds" in audit_live(target)
    print(f"[OK] Reloaded {len(saved)} outputs without add-on")


if __name__ == "__main__":
    bpy.ops.wm.read_factory_settings(use_empty=True)
    card2strand.register()
    center = bpy.data.objects.new("Head center", None)
    bpy.context.scene.collection.objects.link(center)
    bpy.context.scene.card2strand.head_center_obj = center
    check_twins()
    check_short()
    check_curls_and_blur()
    check_volume_retries()
    check_braids("RIGID")
    check_braids("SURFACE")
    check_pigment()
    check_scale_and_preview()
    check_reload()
    print("ARCHETYPES_INTEGRATION_OK")
