"""Native Surface Follow. Three evaluated corners per point, no handlers."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import bpy
import numpy as np

from .surface_collision_gn import _live_collision, _set_input, set_live_collision_enabled

__all__ = ["attach_surface_follow", "set_live_collision_enabled", "_live_collision", "_set_input"]


def _crown_position(
    node: Callable[..., bpy.types.Node],
    attr: Callable[..., bpy.types.NodeSocket],
    link: Callable[[bpy.types.NodeSocket, bpy.types.NodeSocket], Any],
    anchors: Sequence[bpy.types.NodeSocket],
    ordinary: bpy.types.NodeSocket,
) -> bpy.types.NodeSocket:
    """Mirror core.crown.frame on evaluated source vertices, without handlers."""

    def vec(operation: str, a: Any, b: Any, x: float, y: float) -> bpy.types.NodeSocket:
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
        component = vec("SCALE", axis, local.outputs[j], -1180, 1660 - 240 * j)
        pos = vec("ADD", pos, component, -950 + 205 * j, 1660 - 115 * j)
    select = node("GeometryNodeSwitch", -100, 960)
    select.input_type = "VECTOR"
    link(attr("is_crown", -330, 1010, "BOOLEAN"), select.inputs["Switch"])
    link(ordinary, select.inputs["False"])
    link(pos, select.inputs["True"])
    return select.outputs[0]


def _build_surface_interface(
    ng: bpy.types.GeometryNodeTree, cards_obj: bpy.types.Object, *, live_collision: bool,
    live_collision_viewport: bool, head_collider: bpy.types.Object | None,
    clothing_collection: bpy.types.Collection | None, head_center_obj: bpy.types.Object | None,
    clearance_m: float, ceiling_z: float,
) -> tuple[bpy.types.NodeTreeInterfaceSocket, dict[str, bpy.types.NodeTreeInterfaceSocket]]:
    for direction in ("INPUT", "OUTPUT"):
        ng.interface.new_socket(name="Geometry", in_out=direction, socket_type="NodeSocketGeometry")
    cards_sock = ng.interface.new_socket(name="Hair Cards", in_out="INPUT", socket_type="NodeSocketObject")
    cards_sock.default_value = cards_obj
    collision_inputs: dict[str, bpy.types.NodeTreeInterfaceSocket] = {}
    if live_collision and (head_collider is not None or clothing_collection is not None):
        specs = (
            ("Live Collision", "Bool", True),
            ("Viewport Collision", "Bool", bool(live_collision_viewport)),
            ("Head Collider", "Object", head_collider),
            ("Body / Clothing", "Collection", clothing_collection),
            ("Head Center", "Object", head_center_obj),
            ("Collision Clearance", "Float", float(clearance_m)),
            ("Collision Ceiling Z", "Float", float(ceiling_z)),
        )
        for name, kind, default in specs:
            socket = ng.interface.new_socket(name=name, in_out="INPUT", socket_type="NodeSocket" + kind)
            socket.default_value = default
            collision_inputs[name] = socket
    return cards_sock, collision_inputs


def _build_surface_sampler(
    node: Callable[..., bpy.types.Node],
    attr: Callable[..., bpy.types.NodeSocket],
    link: Callable[[bpy.types.NodeSocket, bpy.types.NodeSocket], Any],
    gin: bpy.types.Node,
    curves_obj: bpy.types.Object,
) -> tuple[bpy.types.Node, bpy.types.Node]:
    """Stage 1: Sample Position and Normal on the deformed subdivided card surface."""
    source = node("GeometryNodeObjectInfo", -1140, 530)
    source.transform_space = "RELATIVE"
    link(gin.outputs["Hair Cards"], source.inputs["Object"])
    weight = attr("edge_t", -640, 585)
    third = attr("face_t", -380, 585)

    pos_blend = nrm_blend = None
    anchors: list[bpy.types.NodeSocket] = []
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
    return set_base, cap_n


def _build_frame_offsets(
    node: Callable[..., bpy.types.Node],
    attr: Callable[..., bpy.types.NodeSocket],
    link: Callable[[bpy.types.NodeSocket, bpy.types.NodeSocket], Any],
    curves_obj: bpy.types.Object,
    cap_n: bpy.types.Node,
) -> tuple[bpy.types.Node, bpy.types.Node, bpy.types.Node, bpy.types.Node, bpy.types.Node | None]:
    """Stage 2: Smooth C2 orthonormal frame and pre-blur displacement on the curve."""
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

    def neighbour(offset: int, y: float) -> bpy.types.NodeSocket:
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
    t_unit = node("ShaderNodeVectorMath", 440, -200)
    t_unit.operation = "NORMALIZE"
    link(chord.outputs["Vector"], t_unit.inputs[0])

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
    geometry = cap_n.outputs["Geometry"]
    capture = None
    if "groom_delta" in curves_obj.data.attributes:
        # Resolve in the same pre-blur frame as the measured bind axes. The
        # stored vector is applied *after* blur so the safety gap survives it.
        xyz = node("ShaderNodeSeparateXYZ", 370, 1040)
        link(attr("groom_delta", 130, 1040, "FLOAT_VECTOR"), xyz.inputs[0])
        cross = node("ShaderNodeVectorMath", 380, 1340)
        cross.operation = "CROSS_PRODUCT"
        link(t_unit.outputs[0], cross.inputs[0])
        link(b_unit.outputs[0], cross.inputs[1])
        delta = None
        for i, axis in enumerate((cross, b_unit, t_unit)):
            scale = node("ShaderNodeVectorMath", 630, 1380 - 240 * i)
            scale.operation = "SCALE"
            link(axis.outputs[0], scale.inputs[0])
            link(xyz.outputs[i], scale.inputs["Scale"])
            if delta is None:
                delta = scale.outputs[0]
            else:
                add = node("ShaderNodeVectorMath", 800 + 180 * i, 1460 - 240 * i)
                add.operation = "ADD"
                link(delta, add.inputs[0])
                link(scale.outputs[0], add.inputs[1])
                delta = add.outputs[0]
        capture = node("GeometryNodeCaptureAttribute", 1310, 640)
        capture.domain = "POINT"
        capture.capture_items.new("VECTOR", name="GroomDelta")
        link(geometry, capture.inputs["Geometry"])
        link(delta, capture.inputs["GroomDelta"])
        geometry = capture.outputs["Geometry"]
    link(geometry, set_off.inputs["Geometry"])
    link(off2.outputs["Vector"], set_off.inputs["Offset"])
    return n_unit, b_unit, t_unit, set_off, capture


def _capture_bind_axes(
    curves_obj: bpy.types.Object,
    ng: bpy.types.GeometryNodeTree,
    node: Callable[..., bpy.types.Node],
    link: Callable[[bpy.types.NodeSocket, bpy.types.NodeSocket], Any],
    cap_n: bpy.types.Node,
    axes_nodes: Sequence[bpy.types.Node],
    output: bpy.types.NodeSocket,
    final: bpy.types.NodeSocket,
) -> list[np.ndarray]:
    """Capture the real axes used by Blender once, before displacement."""
    temporary: list[bpy.types.Node] = []
    geometry = cap_n.outputs["Geometry"]
    axes: list[np.ndarray] = []
    try:
        for i, axis in enumerate(axes_nodes):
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
        link(final, output)
        for item in temporary:
            ng.nodes.remove(item)
    return axes


def attach_surface_follow(
    curves_obj: bpy.types.Object, cards_obj: bpy.types.Object, *, live_collision: bool = False,
    live_collision_viewport: bool = True, head_collider: bpy.types.Object | None = None,
    clothing_collection: bpy.types.Collection | None = None,
    head_center_obj: bpy.types.Object | None = None, clearance_m: float = 0.0025,
    ceiling_z: float = -0.056, head_radius: float = 0.105,
) -> list[np.ndarray]:
    """Build Surface Follow and return its pre-collision offsets basis.

    Only supplied targets get a live pass. Without a head reference, the
    curves object's origin and axes define the head frame.
    """
    ng = bpy.data.node_groups.new(f"{curves_obj.name} • Surface Follow", "GeometryNodeTree")
    ng["c2s_generated"] = True
    mod = curves_obj.modifiers.new("Hair • Surface Follow", "NODES")
    mod.node_group = ng
    cards_sock, collision_inputs = _build_surface_interface(
        ng, cards_obj, live_collision=live_collision, live_collision_viewport=live_collision_viewport,
        head_collider=head_collider, clothing_collection=clothing_collection,
        head_center_obj=head_center_obj, clearance_m=clearance_m, ceiling_z=ceiling_z,
    )
    link = ng.links.new

    def node(kind: str, x: float, y: float = 0.0) -> bpy.types.Node:
        n = ng.nodes.new(kind)
        n.location = (x, y)
        return n

    def attr(key: str, x: float, y: float, kind: str = "FLOAT") -> bpy.types.NodeSocket:
        n = node("GeometryNodeInputNamedAttribute", x, y)
        n.data_type = kind
        n.inputs["Name"].default_value = key
        return n.outputs[0]

    gin = node("NodeGroupInput", -1420, 440)
    set_base, cap_n = _build_surface_sampler(node, attr, link, gin, curves_obj)
    n_unit, b_unit, t_unit, set_off, capture = _build_frame_offsets(node, attr, link, curves_obj, cap_n)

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
    final = set_fin.outputs["Geometry"]
    if curves_obj.get("c2s_plait"):
        # Rigid braids store the weave in crown_coord. Surface-bound plaits
        # add it to the deformed spine. Neither should blur the crossings.
        final = (
            set_base.outputs["Geometry"]
            if "crown_coord" in curves_obj.data.attributes
            else set_off.outputs["Geometry"]
        )
    if capture is not None:
        groom = node("GeometryNodeSetPosition", 2100, 320)
        link(final, groom.inputs["Geometry"])
        link(capture.outputs["GroomDelta"], groom.inputs["Offset"])
        final = groom.outputs["Geometry"]
    output_x = 2340
    if collision_inputs:
        final, output_x = _live_collision(
            node, link, final, float(head_radius), head_center_obj is not None,
            clothing_collection is not None, head_collider is not None,
            "is_crown" in curves_obj.data.attributes,
        )
    output = node("NodeGroupOutput", output_x, 320).inputs[0]
    link(final, output)

    _set_input(mod, cards_sock.identifier, cards_obj)
    curves_obj["c2s_socket"] = cards_sock.identifier
    if collision_inputs:
        for socket in collision_inputs.values():
            if socket.default_value is not None:
                _set_input(mod, socket.identifier, socket.default_value)
        curves_obj["c2s_live_col_socket"] = collision_inputs["Live Collision"].identifier

    return _capture_bind_axes(curves_obj, ng, node, link, cap_n, (n_unit, b_unit, t_unit), output, final)
