"""Native Surface Follow. Three evaluated corners per point, no handlers."""
from __future__ import annotations

import bpy
import numpy as np


def _crown_position(node, attr, link, anchors, ordinary):
    """Mirror core.crown.frame on evaluated source vertices, without handlers."""
    def vec(operation, a, b, x, y):
        v = node("ShaderNodeVectorMath", x, y)
        v.operation = operation
        link(a, v.inputs[0])
        if b is not None:
            link(b, v.inputs["Scale"] if operation == "SCALE" else v.inputs[1])
        return v.outputs["Vector"]

    a, b, c = anchors
    ab = vec("SUBTRACT", b, a, -2100, 1600)
    ac = vec("SUBTRACT", c, a, -2100, 1350)
    normal = vec("CROSS_PRODUCT", ab, ac, -1870, 1300)
    xt = vec("NORMALIZE", ab, None, -1630, 1600)
    zt = vec("NORMALIZE", normal, None, -1630, 1300)
    yt = vec("CROSS_PRODUCT", zt, xt, -1400, 1500)
    local = node("ShaderNodeSeparateXYZ", -1430, 1020)
    link(attr("crown_coord", -1670, 1020, "FLOAT_VECTOR"), local.inputs[0])
    pos = a
    for j, axis in enumerate((xt, yt, zt)):
        component = vec("SCALE", axis, local.outputs[j], -1180, 1660 - 240*j)
        pos = vec("ADD", pos, component, -950 + 205*j, 1660 - 115*j)
    select = node("GeometryNodeSwitch", -100, 960)
    select.input_type = "VECTOR"
    link(attr("is_crown", -330, 1010, "BOOLEAN"), select.inputs["Switch"])
    link(ordinary, select.inputs["False"])
    link(pos, select.inputs["True"])
    return select.outputs[0]


def attach_surface_follow(curves_obj, cards_obj):
    """Build a library-overridable modifier and return its live offsets basis."""
    ng = bpy.data.node_groups.new(f"{curves_obj.name} • Surface Follow", "GeometryNodeTree")
    ng["c2s_generated"] = True
    mod = curves_obj.modifiers.new("Hair • Surface Follow", "NODES")
    mod.node_group = ng
    for direction in ("INPUT", "OUTPUT"):
        ng.interface.new_socket(name="Geometry", in_out=direction, socket_type="NodeSocketGeometry")
    cards_sock = ng.interface.new_socket(name="Hair Cards", in_out="INPUT", socket_type="NodeSocketObject")
    cards_sock.default_value = cards_obj
    link = ng.links.new

    def node(kind: str, x: float, y: float = 0.0):
        n = ng.nodes.new(kind)
        n.location = (x, y)
        return n

    def attr(key: str, x: float, y: float, kind: str = "FLOAT"):
        n = node("GeometryNodeInputNamedAttribute", x, y)
        n.data_type = kind
        n.inputs["Name"].default_value = key
        return n.outputs[0]

    gin = node("NodeGroupInput", -1420, 440)
    source = node("GeometryNodeObjectInfo", -1140, 530)
    source.transform_space = "RELATIVE"
    link(gin.outputs["Hair Cards"], source.inputs["Object"])
    weight = attr("edge_t", -640, 585)
    third = attr("face_t", -380, 585)

    # Stage 1: Sample Position and Normal on the deformed subdivided card surface
    pos_blend = None
    nrm_blend = None
    anchors = []
    for row, key in enumerate(("Position", "Normal")):
        y = 280.0 - row * 760.0
        field = node("GeometryNodeInput" + key, -1140, y - 100)
        blend = node("ShaderNodeMix", -280, y)
        blend.data_type = "VECTOR"
        link(weight, blend.inputs[0])
        face = node("ShaderNodeMix", -80, y)
        face.data_type = "VECTOR"
        link(third, face.inputs[0])
        link(blend.outputs[1], face.inputs[4])
        for j, name in enumerate(("edge_a", "edge_b", "face_c")):
            sample = node("GeometryNodeSampleIndex", -610, y - 245 * j)
            sample.data_type = "FLOAT_VECTOR"
            sample.domain = "POINT"
            link(source.outputs["Geometry"], sample.inputs["Geometry"])
            link(field.outputs[0], sample.inputs["Value"])
            link(attr(name, -870, y - 245 * j, "INT"), sample.inputs["Index"])
            if row == 0:
                anchors.append(sample.outputs["Value"])
            link(sample.outputs["Value"], blend.inputs[4 + j] if j < 2 else face.inputs[5])
        if row == 0:
            pos_blend = face.outputs[1]
        else:
            nrm_blend = face.outputs[1]

    if "crown_coord" in curves_obj.data.attributes:
        pos_blend = _crown_position(node, attr, link, anchors, pos_blend)
    set_base = node("GeometryNodeSetPosition", 100, 360)
    link(gin.outputs["Geometry"], set_base.inputs["Geometry"])
    link(pos_blend, set_base.inputs["Position"])

    cap_n = node("GeometryNodeCaptureAttribute", 240, 360)
    cap_n.domain = "POINT"
    cap_n.capture_items.new("VECTOR", name="CardNrm")
    link(set_base.outputs["Geometry"], cap_n.inputs["Geometry"])
    link(nrm_blend, cap_n.inputs["CardNrm"])

    # Stage 2: Smooth C2 orthonormal frame directly on the deformed curve
    blur_n = node("GeometryNodeBlurAttribute", 240, 40)
    blur_n.data_type = "FLOAT_VECTOR"
    blur_n.inputs["Iterations"].default_value = 3
    blur_n.inputs["Weight"].default_value = 0.85
    link(cap_n.outputs["CardNrm"], blur_n.inputs["Value"])

    n_unit = node("ShaderNodeVectorMath", 440, 40)
    n_unit.operation = "NORMALIZE"
    link(blur_n.outputs["Value"], n_unit.inputs[0])

    # A centred secant is stable even at unevenly spaced anchors.
    position = node("GeometryNodeInputPosition", -900, -1450).outputs["Position"]

    def neighbour(offset, y):
        index = node("GeometryNodeOffsetPointInCurve", -690, y)
        index.inputs["Offset"].default_value = offset
        sample = node("GeometryNodeFieldAtIndex", -480, y)
        sample.domain = "POINT"
        sample.data_type = "FLOAT_VECTOR"
        link(index.outputs["Point Index"], sample.inputs["Index"])
        link(position, sample.inputs["Value"])
        # Clamp at each root and tip without sampling the adjacent strand.
        choose = node("GeometryNodeSwitch", -270, y)
        choose.input_type = "VECTOR"
        link(index.outputs["Is Valid Offset"], choose.inputs["Switch"])
        link(position, choose.inputs["False"])
        link(sample.outputs["Value"], choose.inputs["True"])
        return choose.outputs[0]

    chord = node("ShaderNodeVectorMath", -60, -1320)
    chord.operation = "SUBTRACT"
    link(neighbour(1, -1320), chord.inputs[0])
    link(neighbour(-1, -1600), chord.inputs[1])
    tangent = chord.outputs["Vector"]
    t_unit = node("ShaderNodeVectorMath", 440, -200)
    t_unit.operation = "NORMALIZE"
    link(tangent, t_unit.inputs[0])

    b_raw = node("ShaderNodeVectorMath", 620, -200)
    b_raw.operation = "CROSS_PRODUCT"
    link(n_unit.outputs["Vector"], b_raw.inputs[0])
    link(t_unit.outputs["Vector"], b_raw.inputs[1])
    b_unit = node("ShaderNodeVectorMath", 800, -200)
    b_unit.operation = "NORMALIZE"
    link(b_raw.outputs["Vector"], b_unit.inputs[0])

    scale_n = node("ShaderNodeVectorMath", 800, 60)
    scale_n.operation = "SCALE"
    link(n_unit.outputs["Vector"], scale_n.inputs[0])
    link(attr("lift", 600, 180), scale_n.inputs["Scale"])

    scale_b = node("ShaderNodeVectorMath", 980, -180)
    scale_b.operation = "SCALE"
    link(b_unit.outputs["Vector"], scale_b.inputs[0])
    link(attr("drift", 780, -380), scale_b.inputs["Scale"])

    scale_t = node("ShaderNodeVectorMath", 980, -480)
    scale_t.operation = "SCALE"
    link(t_unit.outputs["Vector"], scale_t.inputs[0])
    link(attr("ext", 780, -640), scale_t.inputs["Scale"])

    off1 = node("ShaderNodeVectorMath", 1160, 0)
    off1.operation = "ADD"
    link(scale_n.outputs["Vector"], off1.inputs[0])
    link(scale_b.outputs["Vector"], off1.inputs[1])

    off2 = node("ShaderNodeVectorMath", 1340, 0)
    off2.operation = "ADD"
    link(off1.outputs["Vector"], off2.inputs[0])
    link(scale_t.outputs["Vector"], off2.inputs[1])

    set_off = node("GeometryNodeSetPosition", 1520, 320)
    link(cap_n.outputs["Geometry"], set_off.inputs["Geometry"])
    link(off2.outputs["Vector"], set_off.inputs["Offset"])

    # Gentle 2-pass curve polish for glass-smooth combed arcs
    in_p = node("GeometryNodeInputPosition", 1520, -120)
    blur_p = node("GeometryNodeBlurAttribute", 1700, -120)
    blur_p.data_type = "FLOAT_VECTOR"
    blur_p.inputs["Iterations"].default_value = 2
    blur_p.inputs["Weight"].default_value = 0.42
    link(in_p.outputs["Position"], blur_p.inputs["Value"])

    set_fin = node("GeometryNodeSetPosition", 1880, 320)
    link(set_off.outputs["Geometry"], set_fin.inputs["Geometry"])
    link(blur_p.outputs["Value"], set_fin.inputs["Position"])

    # Preserve the exact surface anchor at the root, including after smoothing.
    ends = node("GeometryNodeCurveEndpointSelection", 1620, 620)
    ends.inputs["Start Size"].default_value = 1
    ends.inputs["End Size"].default_value = 0
    invert = node("FunctionNodeBooleanMath", 1840, 620)
    invert.operation = "NOT"
    link(ends.outputs[0], invert.inputs[0])
    link(invert.outputs[0], set_fin.inputs["Selection"])
    output = node("NodeGroupOutput", 2140, 320).inputs[0]
    link(set_fin.outputs["Geometry"], output)

    if hasattr(mod, "properties") and hasattr(mod.properties, "inputs"):
        getattr(mod.properties.inputs, cards_sock.identifier).value = cards_obj
    else:
        mod[cards_sock.identifier] = cards_obj
    curves_obj["c2s_socket"] = cards_sock.identifier

    # Capture the real axes used by Blender once, before displacement. No
    # approximation of Blur Attribute weights or transformed mesh normals.
    temporary = []
    geometry = cap_n.outputs["Geometry"]
    axes = []
    try:
        for i, axis in enumerate((n_unit, b_unit, t_unit)):
            store = node("GeometryNodeStoreNamedAttribute", 0, 0)
            temporary.append(store)
            store.data_type = "FLOAT_VECTOR"
            store.domain = "POINT"
            store.inputs["Name"].default_value = f"_c2s_axis{i}"
            link(geometry, store.inputs["Geometry"])
            link(axis.outputs["Vector"], store.inputs["Value"])
            geometry = store.outputs["Geometry"]
        link(geometry, output)
        bpy.context.view_layer.update()
        data = curves_obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        for i in range(3):
            values = np.empty((len(data.points), 3), np.float32)
            data.attributes[f"_c2s_axis{i}"].data.foreach_get("vector", values.ravel())
            axes.append(values.reshape(len(data.curves), -1, 3))
    finally:
        link(set_fin.outputs["Geometry"], output)
        for item in temporary:
            ng.nodes.remove(item)
    return axes
