"""Build a self-contained, animated hair swatch and an actual Cycles preview.

blender -b --factory-startup --disable-autoexec --python-exit-code 1 -P scripts/build_demo.py
"""
from __future__ import annotations

from pathlib import Path
import sys

import bpy
from mathutils import Vector
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import card2strand


def swatch(scene: bpy.types.Scene) -> bpy.types.Object:
    vertices: list[tuple[float, float, float]] = []
    uvs: list[tuple[float, float]] = []
    faces: list[tuple[int, int, int, int]] = []
    nx, ny = 7, 34
    for j in range(9):
        start = len(vertices)
        lane = (j - 4) / 4.
        phase = j * 1.65
        for row, t in enumerate(np.linspace(0., 1., ny)):
            for column, u in enumerate(np.linspace(0., 1., nx)):
                w = u - .5
                open_fan = .28 + .72 * np.sin(min(t * 3.8, np.pi/2))
                span = .044 * (1. - .97 * t**3.4) * open_fan
                x = (.079 * lane * open_fan + .036 * np.sin(6.2*t - .6 + lane*.46)
                     + .019 * np.sin(8*t + phase)*t + w * span)
                y = (-.038 * (1-lane**2) + .016 * np.cos(8*t + phase)
                     + .012 * w * np.sin(7*t + phase) + .02 * w*w)
                z = (.145 - .023 * (lane+.22*w)**2 - (.29 - .058*lane**2 + .016*np.cos(phase))*t
                     - .006 * w*w)
                vertices.append((x, y, z))
                uvs.append(((j + .01 + u * .98) / 9., 1-t))
                a = start + row * nx + column
                if row and column:
                    faces.append((a - nx - 1, a - 1, a, a - nx))
    mesh = bpy.data.meshes.new("Nine ribbons")
    mesh.from_pydata(vertices, [], faces)
    uv = mesh.uv_layers.new(name="Ribbon UV")
    for loop in mesh.loops:
        uv.data[loop.index].uv = uvs[loop.vertex_index]
    mesh.update()
    cards = bpy.data.objects.new("Cards • animated", mesh)
    scene.collection.objects.link(cards)
    cards.shape_key_add(name="Basis")
    sway = cards.shape_key_add(name="Sway")
    for point, (_, v) in zip(sway.data, uvs):
        point.co.x += .042 * (1 - v)**2
        point.co.y += .025 * np.sin((1-v)*2.5) * (1-v)
    for frame, value in ((1, 0.), (25, 1.), (49, 0.)):
        sway.value = value
        sway.keyframe_insert("value", frame=frame)
    scene.frame_start, scene.frame_end = 1, 49
    scene.frame_set(1)

    # An original, packed linear atlas. Sample it through the public operator.
    img = bpy.data.images.new("Copper and rose", width=512, height=128, float_buffer=True)
    v, u = np.mgrid[0:1:128j, 0:1:512j]
    rgba = np.ones((128, 512, 4), np.float32)
    ramp = np.clip(.32 + .3*np.sin(19*u) + .18*np.sin(52*u) + .35*(1-v), 0., 1.)
    rgba[..., :3] = np.array([.062, .013, .016]) + ramp[..., None]**2 * [.53, .23, .096]
    rgba[..., :3] *= (1. - .64*v**3)[..., None]
    rgba[..., :3] *= (.95 + .09*np.sin(455*u))[..., None]
    img.pixels.foreach_set(rgba.ravel())
    img.pack()
    mat = bpy.data.materials.new("Card color")
    if mat.node_tree is None:
        mat.use_nodes = True
    tex = mat.node_tree.nodes.new("ShaderNodeTexImage")
    tex.image = img
    tex.location = (-540, 240)
    bsdf = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    mat.node_tree.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    mesh.materials.append(mat)
    return cards


def studio(scene: bpy.types.Scene) -> None:
    def aim(obj: bpy.types.Object, loc: tuple[float, float, float]) -> None:
        scene.collection.objects.link(obj)
        obj.location = loc
        obj.rotation_euler = (-Vector(loc)).to_track_quat("-Z", "Y").to_euler()

    camera = bpy.data.objects.new("Swatch", bpy.data.cameras.new("Portrait"))
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = .37
    aim(camera, (.09, -.65, .036))
    scene.camera = camera
    for label, loc, watts, size, rgb in (
        ("Key", (-.29, -.34, .34), 2.8, .36, (1., .90, .82)),
        ("Rim", (.30, .17, .16), 5, .24, (1., .77, .55)),
        ("Fill", (.28, -.32, -.12), 1.7, .33, (.60, .75, 1.)),
    ):
        light = bpy.data.lights.new(label, "AREA")
        light.energy, light.size, light.color = watts, size, rgb
        aim(bpy.data.objects.new(label, light), loc)
    scene.world = bpy.data.worlds.new("Slate")
    if scene.world.node_tree is None:
        scene.world.use_nodes = True
    scene.world.node_tree.nodes.get("Background").inputs[0].default_value = (.009, .013, .027, 1.)
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 48
    scene.cycles.sample_clamp_direct = 8.
    scene.cycles.sample_clamp_indirect = 4.
    scene.cycles.use_denoising = True
    scene.render.resolution_x, scene.render.resolution_y = 768, 896
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = "//card2strand-preview.png"
    for area in bpy.context.screen.areas:
        if area.type == "VIEW_3D":
            view = area.spaces.active
            view.region_3d.view_perspective = "CAMERA"
            view.region_3d.view_camera_zoom = 10
            view.clip_start = .001
            view.overlay.show_overlays = False
            view.show_region_ui = True


def main() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    card2strand.register()
    scene = bpy.context.scene
    settings = scene.card2strand
    settings.source_mesh = swatch(scene)
    settings.output_name = "Copper • Silk"
    settings.hide_source_hair = True
    settings.bundle_size = 42
    settings.window_strength = .13
    settings.root_radius_mm = .185
    settings.wisp_fraction = .047
    settings.flyaway_scale = 1.27
    studio(scene)
    assert bpy.ops.card2strand.generate() == {"FINISHED"}
    print(settings.last_status)
    for frame in (25, 1):
        scene.frame_set(frame)
        assert bpy.ops.card2strand.audit() == {"FINISHED"}
    path = ROOT / "dist" / "card2strand-demo.blend"
    path.parent.mkdir(parents=True, exist_ok=True)
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=False, relative_remap=False)
    bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()
