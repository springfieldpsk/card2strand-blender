"""One-click Principled Hair BSDF (Chiang) material builder for Card2Strand curves."""
from __future__ import annotations

import math
from typing import Any

import bpy

_DEFAULT_WINDOW_LIGHT_DIR: tuple[float, float, float] = (-0.28, -0.743, 0.603)


def _add_node(nt: bpy.types.NodeTree, bl_id: str, x: float, y: float) -> bpy.types.ShaderNode:
    node = nt.nodes.new(bl_id)
    node.location = (x, y)
    return node


def _mix_rgba_socket(mix_node: bpy.types.ShaderNode, name: str) -> bpy.types.NodeSocket:
    for sock in mix_node.inputs:
        if sock.name == name and sock.type == "RGBA":
            return sock
    raise KeyError(f"RGBA input socket '{name}' not found on {mix_node.name}")


def _mix_rgba_output(mix_node: bpy.types.ShaderNode) -> bpy.types.NodeSocket:
    for sock in mix_node.outputs:
        if sock.type == "RGBA":
            return sock
    return mix_node.outputs[0]


def _normalize_light_dir(
    window_light_dir: tuple[float, float, float],
) -> tuple[float, float, float]:
    # Preserve the exact v2.4 socket value, whose length is slightly below one.
    if tuple(window_light_dir) == _DEFAULT_WINDOW_LIGHT_DIR:
        return _DEFAULT_WINDOW_LIGHT_DIR
    length = math.hypot(*window_light_dir)
    if length > 0.0 and math.isfinite(length):
        return (
            window_light_dir[0] / length,
            window_light_dir[1] / length,
            window_light_dir[2] / length,
        )
    return _DEFAULT_WINDOW_LIGHT_DIR


def _build_color_source(
    nt: bpy.types.NodeTree,
    *,
    use_hair_color_attr: bool,
    base_color: tuple[float, float, float],
    color_attribute: str,
    silk: bool,
) -> bpy.types.NodeSocket:
    links = nt.links
    if use_hair_color_attr:
        col_src = _add_node(nt, "ShaderNodeAttribute", -740, 480)
        col_src.attribute_name = color_attribute
        base_out = col_src.outputs["Color"]
    else:
        col_src = _add_node(nt, "ShaderNodeRGB", -740, 480)
        col_src.outputs[0].default_value = (
            float(base_color[0]),
            float(base_color[1]),
            float(base_color[2]),
            1.0,
        )
        base_out = col_src.outputs["Color"]

    if silk and not use_hair_color_attr:
        tone = _add_node(nt, "ShaderNodeAttribute", -750, 730)
        tone.attribute_name = "hair_tone"
        tinted = _add_node(nt, "ShaderNodeVectorMath", -500, 680)
        tinted.operation = "SCALE"
        links.new(base_out, tinted.inputs[0])
        links.new(tone.outputs["Fac"], tinted.inputs["Scale"])
        base_out = tinted.outputs[0]
    return base_out


def _build_base_color_chain(
    nt: bpy.types.NodeTree,
    *,
    use_hair_color_attr: bool,
    base_color: tuple[float, float, float],
    color_attribute: str,
    root_darkening: float,
    calibration: float,
    pigment: float,
    silk: bool,
) -> tuple[bpy.types.ShaderNode, bpy.types.ShaderNode, bpy.types.NodeSocket]:
    links = nt.links
    hair_info = _add_node(nt, "ShaderNodeHairInfo", -980, 180)
    snap_rand = _add_node(nt, "ShaderNodeMath", -740, 260)
    snap_rand.operation = "SNAP"
    snap_rand.inputs[1].default_value = 0.025
    links.new(hair_info.outputs["Random"], snap_rand.inputs[0])

    rand_map = _add_node(nt, "ShaderNodeMapRange", -540, 260)
    rand_map.inputs["From Min"].default_value = 0.0
    rand_map.inputs["From Max"].default_value = 1.0
    rand_map.inputs["To Min"].default_value = 0.88 - 0.42 * calibration
    rand_map.inputs["To Max"].default_value = 1.08 + 0.16 * calibration
    links.new(snap_rand.outputs["Value"], rand_map.inputs["Value"])

    root_map = _add_node(nt, "ShaderNodeMapRange", -740, 20)
    root_map.clamp = True
    root_map.inputs["From Min"].default_value = 0.0
    root_map.inputs["From Max"].default_value = 0.22
    root_map.inputs["To Min"].default_value = float(root_darkening) * (1 - 0.31 * (calibration - pigment))
    root_map.inputs["To Max"].default_value = 1.0
    links.new(hair_info.outputs["Intercept"], root_map.inputs["Value"])

    gain_mul = _add_node(nt, "ShaderNodeMath", -340, 160)
    gain_mul.operation = "MULTIPLY"
    links.new(rand_map.outputs["Result"], gain_mul.inputs[0])
    links.new(root_map.outputs["Result"], gain_mul.inputs[1])

    base_out = _build_color_source(
        nt,
        use_hair_color_attr=use_hair_color_attr,
        base_color=base_color,
        color_attribute=color_attribute,
        silk=silk,
    )
    col_mul = _add_node(nt, "ShaderNodeMix", -140, 340)
    col_mul.data_type = "RGBA"
    col_mul.blend_type = "MULTIPLY"
    col_mul.inputs["Factor"].default_value = 1.0
    links.new(base_out, _mix_rgba_socket(col_mul, "A"))
    links.new(gain_mul.outputs["Value"], _mix_rgba_socket(col_mul, "B"))
    return hair_info, snap_rand, _mix_rgba_output(col_mul)


def _set_hair_bsdf_inputs(
    bsdf: bpy.types.ShaderNode,
    final_col_out: bpy.types.NodeSocket,
    snap_rand: bpy.types.ShaderNode,
    links: bpy.types.NodeLinks,
    *,
    roughness: float,
    radial_roughness: float,
    coat: float,
    ior: float,
) -> None:
    if hasattr(bsdf, "model"):
        bsdf.model = "CHIANG"
    if hasattr(bsdf, "parametrization"):
        bsdf.parametrization = "COLOR"

    links.new(final_col_out, bsdf.inputs["Color"])
    if "Random" in bsdf.inputs:
        links.new(snap_rand.outputs["Value"], bsdf.inputs["Random"])
    for key, val in (
        ("Roughness", float(roughness)),
        ("Radial Roughness", float(radial_roughness)),
        ("Coat", float(coat)),
        ("IOR", float(ior)),
        ("Random Roughness", 0.06),
    ):
        if key in bsdf.inputs:
            bsdf.inputs[key].default_value = val


def _shader_vec(
    nt: bpy.types.NodeTree,
    op: str,
    a: Any,
    b: Any,
    name: str,
    xy: tuple[float, float],
) -> bpy.types.NodeSocket:
    nd = nt.nodes.new("ShaderNodeVectorMath")
    nd.operation = op
    nd.name = "Silk • " + name
    nd.location = xy
    if hasattr(a, "node"):
        nt.links.new(a, nd.inputs[0])
    else:
        nd.inputs[0].default_value = a
    if b is not None:
        if hasattr(b, "node"):
            nt.links.new(b, nd.inputs[1])
        else:
            nd.inputs[1].default_value = b
    return nd.outputs["Value" if op == "DOT_PRODUCT" else "Vector"]


def _shader_scalar(
    nt: bpy.types.NodeTree,
    op: str,
    a: Any,
    b: Any,
    name: str,
    xy: tuple[float, float],
) -> bpy.types.NodeSocket:
    nd = nt.nodes.new("ShaderNodeMath")
    nd.operation = op
    nd.name = "Silk • " + name
    nd.location = xy
    if hasattr(a, "node"):
        nt.links.new(a, nd.inputs[0])
    else:
        nd.inputs[0].default_value = a
    if hasattr(b, "node"):
        nt.links.new(b, nd.inputs[1])
    else:
        nd.inputs[1].default_value = b
    return nd.outputs[0]


def _build_window_sheen(
    nt: bpy.types.NodeTree,
    hair_bsdf: bpy.types.ShaderNode,
    strength: float,
    reflectivity: float = 1.0,
    light_dir: tuple[float, float, float] = _DEFAULT_WINDOW_LIGHT_DIR,
) -> bpy.types.NodeSocket:
    """Chiang plus a fine reflection lobe and a camera-only window highlight."""
    nodes, links = nt.nodes, nt.links
    # 1. Crisp micro-fiber secondary reflection lobe (pearl-cool sheen)
    refl = nodes.new("ShaderNodeBsdfHair")
    refl.name = "Silk • Fibre reflection"
    refl.component = "Reflection"
    refl.location = (180, 700)
    refl.inputs["Color"].default_value = (*(v * reflectivity for v in (0.042, 0.045, 0.052)), 1.0)
    refl.inputs["RoughnessU"].default_value = 0.058
    refl.inputs["RoughnessV"].default_value = 0.215
    refl.inputs["Offset"].default_value = 0.024

    add_dual = nodes.new("ShaderNodeAddShader")
    add_dual.name = "Silk • Silk dual reflection"
    add_dual.location = (400, 480)
    links.new(hair_bsdf.outputs[0], add_dual.inputs[0])
    links.new(refl.outputs[0], add_dual.inputs[1])

    if strength <= 0.0:
        return add_dual.outputs[0]

    # 2. Narrow tangent-aligned Kajiya-Kay window sheen (camera rays only, zero GI noise)
    geom = nodes.new("ShaderNodeNewGeometry")
    geom.name = "Silk • Fibre frame"
    geom.location = (-1040, 960)
    lp = nodes.new("ShaderNodeLightPath")
    lp.location = (20, 1200)

    hv = _shader_vec(nt, "ADD", geom.outputs["Incoming"], light_dir, "Key + view", (-820, 960))
    hv = _shader_vec(nt, "NORMALIZE", hv, None, "Half vector", (-640, 960))
    dot = _shader_vec(nt, "DOT_PRODUCT", geom.outputs["Tangent"], hv, "T dot H", (-460, 960))
    dot2 = _shader_scalar(nt, "MULTIPLY", dot, dot, "Angular deviation", (-280, 960))
    ang = _shader_scalar(nt, "SUBTRACT", 1.0, dot2, "Sine squared", (-100, 960))
    amp = _shader_scalar(nt, "POWER", ang, 132.0, "Silk lobe", (80, 960))
    cam = _shader_scalar(nt, "MULTIPLY", amp, lp.outputs["Is Camera Ray"], "Primary only", (260, 960))
    shine = _shader_scalar(nt, "MULTIPLY", cam, strength, "Window intensity", (440, 960))

    em = nodes.new("ShaderNodeEmission")
    em.name = "Silk • Soft window catch"
    em.location = (620, 960)
    em.inputs["Color"].default_value = (0.94, 0.96, 1.0, 1.0)
    links.new(shine, em.inputs["Strength"])

    add_fin = nodes.new("ShaderNodeAddShader")
    add_fin.name = "Silk • Hair finishing"
    add_fin.location = (640, 560)
    links.new(add_dual.outputs[0], add_fin.inputs[0])
    links.new(em.outputs[0], add_fin.inputs[1])
    return add_fin.outputs[0]


def _silk_reflection(
    nt: bpy.types.NodeTree,
    hair_bsdf: bpy.types.ShaderNode,
    strength: float,
    reflectivity: float = 1.0,
    light_dir: tuple[float, float, float] = _DEFAULT_WINDOW_LIGHT_DIR,
) -> bpy.types.NodeSocket:
    """Backward-compatible alias for `_build_window_sheen`."""
    return _build_window_sheen(nt, hair_bsdf, strength, reflectivity=reflectivity, light_dir=light_dir)


def _build_shader_output(
    nt: bpy.types.NodeTree,
    shader_out: bpy.types.NodeSocket,
    final_col_out: bpy.types.NodeSocket,
    hair_info: bpy.types.ShaderNode,
    *,
    backlit_translucency: float,
    flyaway_shadow_alpha: float,
    silk: bool,
    calibration: float,
) -> None:
    links = nt.links
    # Subtle backlit translucency toward tips
    if backlit_translucency > 1e-4:
        translucent = _add_node(nt, "ShaderNodeBsdfTranslucent", 100, -40)
        links.new(final_col_out, translucent.inputs["Color"])

        tr_fac = _add_node(nt, "ShaderNodeMapRange", -140, -60)
        tr_fac.clamp = True
        tr_fac.inputs["From Min"].default_value = 0.15
        tr_fac.inputs["From Max"].default_value = 0.95
        tr_fac.inputs["To Min"].default_value = 0.02 * float(backlit_translucency)
        tr_fac.inputs["To Max"].default_value = float(backlit_translucency)
        links.new(hair_info.outputs["Intercept"], tr_fac.inputs["Value"])

        mix_tr = _add_node(nt, "ShaderNodeMixShader", 360, 220)
        links.new(tr_fac.outputs["Result"], mix_tr.inputs["Fac"])
        links.new(shader_out, mix_tr.inputs[1])
        links.new(translucent.outputs["BSDF"], mix_tr.inputs[2])
        shader_out = mix_tr.outputs["Shader"]

    # Softer shadow rays on flyaways so wispy edge hairs stay airy over face/skin
    if flyaway_shadow_alpha > 1e-4:
        lp = _add_node(nt, "ShaderNodeLightPath", 100, 560)
        fly_attr = _add_node(nt, "ShaderNodeAttribute", -140, 560)
        fly_attr.attribute_name = "fuzz" if silk else "is_flyaway"

        sh_w = _add_node(nt, "ShaderNodeMath", 100, 440)
        sh_w.operation = "MULTIPLY_ADD"
        sh_w.inputs[1].default_value = float(flyaway_shadow_alpha)
        sh_w.inputs[2].default_value = 0.32 * calibration
        links.new(fly_attr.outputs["Fac"], sh_w.inputs[0])

        sh_fac = _add_node(nt, "ShaderNodeMath", 340, 480)
        sh_fac.operation = "MULTIPLY"
        links.new(lp.outputs["Is Shadow Ray"], sh_fac.inputs[0])
        links.new(sh_w.outputs["Value"], sh_fac.inputs[1])

        transp = _add_node(nt, "ShaderNodeBsdfTransparent", 360, 0)
        mix_sh = _add_node(nt, "ShaderNodeMixShader", 580, 220)
        links.new(sh_fac.outputs["Value"], mix_sh.inputs["Fac"])
        links.new(shader_out, mix_sh.inputs[1])
        links.new(transp.outputs["BSDF"], mix_sh.inputs[2])
        shader_out = mix_sh.outputs["Shader"]

    out_node = _add_node(nt, "ShaderNodeOutputMaterial", 820, 220)
    links.new(shader_out, out_node.inputs["Surface"])


def _apply_silk_bsdf(
    mat: bpy.types.Material,
    nt: bpy.types.NodeTree,
    bsdf: bpy.types.ShaderNode,
    snap_rand: bpy.types.ShaderNode,
    *,
    roughness: float,
    radial_roughness: float,
    calibration: float,
    pigment: float,
    backlit_translucency: float,
    window_strength: float,
    window_light_dir: tuple[float, float, float],
) -> tuple[bpy.types.NodeSocket, float]:
    # Pale fibres support a second cold reflection. On saturated dyes
    # let the coloured transmission dominate the neutral highlight.
    bsdf.inputs["Roughness"].default_value = roughness * (1 - 0.22 * calibration)
    bsdf.inputs["Radial Roughness"].default_value = radial_roughness * (1 - 0.22 * calibration)
    mat.cycles.emission_sampling = "NONE"
    snap_rand.inputs[1].default_value = 0.02
    bsdf.inputs["Random Roughness"].default_value = 0.02
    sheen = 1 - 0.96 * pigment
    light_dir = _normalize_light_dir(window_light_dir)
    shader_out = _build_window_sheen(nt, bsdf, window_strength * sheen, sheen, light_dir=light_dir)
    return shader_out, backlit_translucency * (1 - 0.56 * calibration)


def build_principled_hair_material(
    name: str = "M_Card2Strand_Hair",
    *,
    use_hair_color_attr: bool = True,
    base_color: tuple[float, float, float] = (0.55, 0.48, 0.44),
    roughness: float = 0.26,
    radial_roughness: float = 0.34,
    coat: float = 0.0,
    ior: float = 1.54,
    root_darkening: float = 0.78,
    backlit_translucency: float = 0.14,
    flyaway_shadow_alpha: float = 0.45,
    replace_existing: bool = True,
    silk: bool = False,
    window_strength: float = 0.28,
    window_light_dir: tuple[float, float, float] = _DEFAULT_WINDOW_LIGHT_DIR,
    color_attribute: str = "hair_color",
    calibration: float = 0.0,
    pigment: float = 0.0,
) -> bpy.types.Material:
    """Build an anti-flicker Principled Hair BSDF (Chiang) Cycles material."""
    mat = (
        bpy.data.materials[name]
        if replace_existing and name in bpy.data.materials
        else bpy.data.materials.new(name=name)
    )
    if mat.node_tree is None:
        mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    hair_info, snap_rand, final_col_out = _build_base_color_chain(
        nt, use_hair_color_attr=use_hair_color_attr, base_color=base_color,
        color_attribute=color_attribute, root_darkening=root_darkening,
        calibration=calibration, pigment=pigment, silk=silk,
    )
    bsdf = _add_node(nt, "ShaderNodeBsdfHairPrincipled", 100, 320)
    _set_hair_bsdf_inputs(
        bsdf, final_col_out, snap_rand, nt.links,
        roughness=roughness, radial_roughness=radial_roughness, coat=coat, ior=ior,
    )
    shader_out = bsdf.outputs["BSDF"]
    if silk:
        shader_out, backlit_translucency = _apply_silk_bsdf(
            mat, nt, bsdf, snap_rand, roughness=roughness, radial_roughness=radial_roughness,
            calibration=calibration, pigment=pigment, backlit_translucency=backlit_translucency,
            window_strength=window_strength, window_light_dir=window_light_dir,
        )
    _build_shader_output(
        nt, shader_out, final_col_out, hair_info,
        backlit_translucency=backlit_translucency, flyaway_shadow_alpha=flyaway_shadow_alpha,
        silk=silk, calibration=calibration,
    )
    return mat
