"""One-click Principled Hair BSDF (Chiang) material builder for Card2Strand curves."""
from __future__ import annotations

import math

import bpy

_DEFAULT_WINDOW_LIGHT_DIR = (-0.28, -0.743, 0.603)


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
    window_strength: float = .28,
    window_light_dir: tuple[float, float, float] = _DEFAULT_WINDOW_LIGHT_DIR,
    color_attribute: str = "hair_color",
    calibration: float = 0.,
    pigment: float = 0.,
) -> bpy.types.Material:
    """Build an anti-flicker Principled Hair BSDF (Chiang) Cycles material.

    Node graph features:
      - Reads `Attribute("hair_color")` per-point color (or falls back to `base_color`).
      - Quantizes `Hair Info.Random` (`SNAP`, step `0.025`) to guarantee deterministic
        cross-device / render-farm tonal stability with subtle strand-to-strand variation.
      - Applies gentle scalp-root AO darkening (`Intercept 0.0..0.22 -> root_darkening..1.0`).
      - Blends subtle backlit `BsdfTranslucent` along tips and softens shadow rays on
        flyaway wisps so thin edge hairs never darken facial skin.
    """
    if replace_existing and name in bpy.data.materials:
        mat = bpy.data.materials[name]
    else:
        mat = bpy.data.materials.new(name=name)

    if mat.node_tree is None:
        mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    links = nt.links

    def add_node(bl_id: str, x: float, y: float) -> bpy.types.ShaderNode:
        n = nt.nodes.new(bl_id)
        n.location = (x, y)
        return n

    hair_info = add_node("ShaderNodeHairInfo", -980, 180)

    # Quantized random for flicker-free cross-node fiber variation
    snap_rand = add_node("ShaderNodeMath", -740, 260)
    snap_rand.operation = "SNAP"
    snap_rand.inputs[1].default_value = 0.025
    links.new(hair_info.outputs["Random"], snap_rand.inputs[0])

    # Subtle per-strand brightness jitter [0.88, 1.08]
    rand_map = add_node("ShaderNodeMapRange", -540, 260)
    rand_map.inputs["From Min"].default_value = 0.0
    rand_map.inputs["From Max"].default_value = 1.0
    rand_map.inputs["To Min"].default_value = .88 - .42*calibration
    rand_map.inputs["To Max"].default_value = 1.08 + .16*calibration
    links.new(snap_rand.outputs["Value"], rand_map.inputs["Value"])

    # Root AO darkening over first 22% of strand length
    root_map = add_node("ShaderNodeMapRange", -740, 20)
    root_map.clamp = True
    root_map.inputs["From Min"].default_value = 0.0
    root_map.inputs["From Max"].default_value = 0.22
    root_map.inputs["To Min"].default_value = float(root_darkening)*(1-.31*(calibration-pigment))
    root_map.inputs["To Max"].default_value = 1.0
    links.new(hair_info.outputs["Intercept"], root_map.inputs["Value"])

    # Combine root AO * strand brightness
    gain_mul = add_node("ShaderNodeMath", -340, 160)
    gain_mul.operation = "MULTIPLY"
    links.new(rand_map.outputs["Result"], gain_mul.inputs[0])
    links.new(root_map.outputs["Result"], gain_mul.inputs[1])

    # Base color source: Attribute("hair_color") or RGB constant
    if use_hair_color_attr:
        col_src = add_node("ShaderNodeAttribute", -740, 480)
        col_src.attribute_name = color_attribute
        base_out = col_src.outputs["Color"]
    else:
        col_src = add_node("ShaderNodeRGB", -740, 480)
        col_src.outputs[0].default_value = (
            float(base_color[0]),
            float(base_color[1]),
            float(base_color[2]),
            1.0,
        )
        base_out = col_src.outputs["Color"]

    if silk and not use_hair_color_attr:
        tone = add_node("ShaderNodeAttribute", -750, 730)
        tone.attribute_name = "hair_tone"
        tinted = add_node("ShaderNodeVectorMath", -500, 680)
        tinted.operation = "SCALE"
        links.new(base_out, tinted.inputs[0])
        links.new(tone.outputs["Fac"], tinted.inputs["Scale"])
        base_out = tinted.outputs[0]

    # Multiply base color by (root_AO * rand_brightness)
    col_mul = add_node("ShaderNodeMix", -140, 340)
    col_mul.data_type = "RGBA"
    col_mul.blend_type = "MULTIPLY"
    col_mul.inputs["Factor"].default_value = 1.0
    links.new(base_out, _mix_rgba_socket(col_mul, "A"))
    links.new(gain_mul.outputs["Value"], _mix_rgba_socket(col_mul, "B"))
    final_col_out = _mix_rgba_output(col_mul)

    # Principled Hair BSDF (Chiang)
    bsdf = add_node("ShaderNodeBsdfHairPrincipled", 100, 320)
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

    # Subtle backlit translucency toward tips
    shader_out = bsdf.outputs["BSDF"]
    if silk:
        # Pale fibres support a second cold reflection. On saturated dyes
        # let the coloured transmission dominate the neutral highlight.
        bsdf.inputs["Roughness"].default_value = roughness*(1-.22*calibration)
        bsdf.inputs["Radial Roughness"].default_value = radial_roughness*(1-.22*calibration)
        backlit_translucency *= 1-.56*calibration
        mat.cycles.emission_sampling = "NONE"
        snap_rand.inputs[1].default_value = .02
        bsdf.inputs["Random Roughness"].default_value = .02
        sheen = 1-.96*pigment
        # Preserve the exact v2.4 socket value, whose length is slightly below one.
        light_dir = _DEFAULT_WINDOW_LIGHT_DIR
        if tuple(window_light_dir) != _DEFAULT_WINDOW_LIGHT_DIR:
            length = math.hypot(*window_light_dir)
            if length > 0. and math.isfinite(length):
                light_dir = tuple(v / length for v in window_light_dir)
        shader_out = _silk_reflection(nt, bsdf, window_strength*sheen, sheen, light_dir=light_dir)

    if backlit_translucency > 1e-4:
        translucent = add_node("ShaderNodeBsdfTranslucent", 100, -40)
        links.new(final_col_out, translucent.inputs["Color"])

        tr_fac = add_node("ShaderNodeMapRange", -140, -60)
        tr_fac.clamp = True
        tr_fac.inputs["From Min"].default_value = 0.15
        tr_fac.inputs["From Max"].default_value = 0.95
        tr_fac.inputs["To Min"].default_value = 0.02 * float(backlit_translucency)
        tr_fac.inputs["To Max"].default_value = float(backlit_translucency)
        links.new(hair_info.outputs["Intercept"], tr_fac.inputs["Value"])

        mix_tr = add_node("ShaderNodeMixShader", 360, 220)
        links.new(tr_fac.outputs["Result"], mix_tr.inputs["Fac"])
        links.new(shader_out, mix_tr.inputs[1])
        links.new(translucent.outputs["BSDF"], mix_tr.inputs[2])
        shader_out = mix_tr.outputs["Shader"]

    # Softer shadow rays on flyaways so wispy edge hairs stay airy over face/skin
    if flyaway_shadow_alpha > 1e-4:
        lp = add_node("ShaderNodeLightPath", 100, 560)
        fly_attr = add_node("ShaderNodeAttribute", -140, 560)
        fly_attr.attribute_name = "fuzz" if silk else "is_flyaway"

        sh_w = add_node("ShaderNodeMath", 100, 440)
        sh_w.operation = "MULTIPLY_ADD"
        sh_w.inputs[1].default_value = float(flyaway_shadow_alpha)
        sh_w.inputs[2].default_value = .32*calibration
        links.new(fly_attr.outputs["Fac"], sh_w.inputs[0])

        sh_fac = add_node("ShaderNodeMath", 340, 480)
        sh_fac.operation = "MULTIPLY"
        links.new(lp.outputs["Is Shadow Ray"], sh_fac.inputs[0])
        links.new(sh_w.outputs["Value"], sh_fac.inputs[1])

        transp = add_node("ShaderNodeBsdfTransparent", 360, 0)
        mix_sh = add_node("ShaderNodeMixShader", 580, 220)
        links.new(sh_fac.outputs["Value"], mix_sh.inputs["Fac"])
        links.new(shader_out, mix_sh.inputs[1])
        links.new(transp.outputs["BSDF"], mix_sh.inputs[2])
        shader_out = mix_sh.outputs["Shader"]

    out_node = add_node("ShaderNodeOutputMaterial", 820, 220)
    links.new(shader_out, out_node.inputs["Surface"])
    return mat


def _silk_reflection(nt, hair_bsdf, strength, reflectivity=1., light_dir=_DEFAULT_WINDOW_LIGHT_DIR):
    """Chiang plus a fine reflection lobe and a camera-only window highlight."""
    nodes, links = nt.nodes, nt.links
    # 1. Crisp micro-fiber secondary reflection lobe (pearl-cool sheen)
    refl = nodes.new("ShaderNodeBsdfHair")
    refl.name = "Silk • Fibre reflection"
    refl.component = "Reflection"
    refl.location = (180, 700)
    refl.inputs["Color"].default_value = (*(v*reflectivity for v in (.042, .045, .052)), 1.)
    refl.inputs["RoughnessU"].default_value = 0.058
    refl.inputs["RoughnessV"].default_value = 0.215
    refl.inputs["Offset"].default_value = 0.024

    add_dual = nodes.new("ShaderNodeAddShader")
    add_dual.name = "Silk • Silk dual reflection"
    add_dual.location = (400, 480)
    links.new(hair_bsdf.outputs[0], add_dual.inputs[0])
    links.new(refl.outputs[0], add_dual.inputs[1])

    if strength <= 0.:
        return add_dual.outputs[0]

    # 2. Narrow tangent-aligned Kajiya-Kay window sheen (camera rays only, zero GI noise)
    geom = nodes.new("ShaderNodeNewGeometry")
    geom.name = "Silk • Fibre frame"
    geom.location = (-1040, 960)
    lp = nodes.new("ShaderNodeLightPath")
    lp.location = (20, 1200)

    def vec(op, a, b, name, xy):
        nd = nodes.new("ShaderNodeVectorMath")
        nd.operation = op
        nd.name = "Silk • " + name
        nd.location = xy
        if hasattr(a, "node"):
            links.new(a, nd.inputs[0])
        else:
            nd.inputs[0].default_value = a
        if b is not None:
            if hasattr(b, "node"):
                links.new(b, nd.inputs[1])
            else:
                nd.inputs[1].default_value = b
        return nd.outputs["Value" if op == "DOT_PRODUCT" else "Vector"]

    def scl(op, a, b, name, xy):
        nd = nodes.new("ShaderNodeMath")
        nd.operation = op
        nd.name = "Silk • " + name
        nd.location = xy
        if hasattr(a, "node"):
            links.new(a, nd.inputs[0])
        else:
            nd.inputs[0].default_value = a
        if hasattr(b, "node"):
            links.new(b, nd.inputs[1])
        else:
            nd.inputs[1].default_value = b
        return nd.outputs[0]

    hv = vec("ADD", geom.outputs["Incoming"], light_dir, "Key + view", (-820, 960))
    hv = vec("NORMALIZE", hv, None, "Half vector", (-640, 960))
    dot = vec("DOT_PRODUCT", geom.outputs["Tangent"], hv, "T dot H", (-460, 960))
    dot2 = scl("MULTIPLY", dot, dot, "Angular deviation", (-280, 960))
    ang = scl("SUBTRACT", 1.0, dot2, "Sine squared", (-100, 960))
    amp = scl("POWER", ang, 132.0, "Silk lobe", (80, 960))
    cam = scl("MULTIPLY", amp, lp.outputs["Is Camera Ray"], "Primary only", (260, 960))
    shine = scl("MULTIPLY", cam, strength, "Window intensity", (440, 960))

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
