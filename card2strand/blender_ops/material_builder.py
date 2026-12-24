"""One-click Principled Hair BSDF (Chiang) material builder for Card2Strand curves."""
from __future__ import annotations

import bpy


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

    if not mat.use_nodes:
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
    rand_map.inputs["To Min"].default_value = 0.88
    rand_map.inputs["To Max"].default_value = 1.08
    links.new(snap_rand.outputs["Value"], rand_map.inputs["Value"])

    # Root AO darkening over first 22% of strand length
    root_map = add_node("ShaderNodeMapRange", -740, 20)
    root_map.clamp = True
    root_map.inputs["From Min"].default_value = 0.0
    root_map.inputs["From Max"].default_value = 0.22
    root_map.inputs["To Min"].default_value = float(root_darkening)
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
        col_src.attribute_name = "hair_color"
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
        links.new(bsdf.outputs["BSDF"], mix_tr.inputs[1])
        links.new(translucent.outputs["BSDF"], mix_tr.inputs[2])
        shader_out = mix_tr.outputs["Shader"]

    # Softer shadow rays on flyaways so wispy edge hairs stay airy over face/skin
    if flyaway_shadow_alpha > 1e-4:
        lp = add_node("ShaderNodeLightPath", 100, 560)
        fly_attr = add_node("ShaderNodeAttribute", -140, 560)
        fly_attr.attribute_name = "is_flyaway"

        sh_w = add_node("ShaderNodeMath", 100, 440)
        sh_w.operation = "MULTIPLY"
        sh_w.inputs[1].default_value = float(flyaway_shadow_alpha)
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
