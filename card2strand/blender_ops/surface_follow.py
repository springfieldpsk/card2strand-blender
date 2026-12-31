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


def _set_input(mod, identifier, value):
    if hasattr(mod, "properties") and hasattr(mod.properties, "inputs"):
        getattr(mod.properties.inputs, identifier).value = value
    else:
        mod[identifier] = value


def set_live_collision_enabled(curves_obj, enabled: bool):
    """Toggle the optional pass during binding. Older grooms have no switch."""
    identifier = curves_obj.get("c2s_live_col_socket")
    if not identifier:
        return
    for mod in curves_obj.modifiers:
        if mod.type != "NODES" or not mod.node_group or not mod.node_group.get("c2s_generated"):
            continue
        socket = mod.node_group.interface.items_tree.get("Live Collision")
        if socket and socket.identifier == identifier:
            _set_input(mod, identifier, bool(enabled))
            curves_obj.data.update_tag()
            return


def attach_surface_follow(
    curves_obj,
    cards_obj,
    *,
    live_collision: bool = False,
    live_collision_viewport: bool = True,
    head_collider=None,
    clothing_collection=None,
    head_center_obj=None,
    clearance_m: float = 0.0025,
    ceiling_z: float = -0.056,
    head_radius: float = 0.105,
):
    """Build Surface Follow and return its pre-collision offsets basis.

    Only supplied targets get a live pass. Without a head reference, the
    curves object's origin and axes define the head frame.
    """
    ng = bpy.data.node_groups.new(f"{curves_obj.name} • Surface Follow", "GeometryNodeTree")
    ng["c2s_generated"] = True
    mod = curves_obj.modifiers.new("Hair • Surface Follow", "NODES")
    mod.node_group = ng
    for direction in ("INPUT", "OUTPUT"):
        ng.interface.new_socket(name="Geometry", in_out=direction, socket_type="NodeSocketGeometry")
    cards_sock = ng.interface.new_socket(name="Hair Cards", in_out="INPUT", socket_type="NodeSocketObject")
    cards_sock.default_value = cards_obj
    collision_inputs = {}
    if live_collision and (head_collider is not None or clothing_collection is not None):
        for name, kind, default in (
            ("Live Collision", "Bool", True),
            ("Viewport Collision", "Bool", bool(live_collision_viewport)),
            ("Head Collider", "Object", head_collider),
            ("Body / Clothing", "Collection", clothing_collection),
            ("Head Center", "Object", head_center_obj),
            ("Collision Clearance", "Float", float(clearance_m)),
            ("Collision Ceiling Z", "Float", float(ceiling_z)),
        ):
            socket = ng.interface.new_socket(name=name, in_out="INPUT", socket_type="NodeSocket" + kind)
            socket.default_value = default
            collision_inputs[name] = socket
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
    geometry = cap_n.outputs["Geometry"]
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
            scale = node("ShaderNodeVectorMath", 630, 1380-240*i)
            scale.operation = "SCALE"
            link(axis.outputs[0], scale.inputs[0])
            link(xyz.outputs[i], scale.inputs["Scale"])
            if delta is None:
                delta = scale.outputs[0]
            else:
                add = node("ShaderNodeVectorMath", 800+180*i, 1460-240*i)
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
        final = (set_base.outputs["Geometry"] if "crown_coord" in curves_obj.data.attributes
                 else set_off.outputs["Geometry"])
    if "groom_delta" in curves_obj.data.attributes:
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
        link(final, output)
        for item in temporary:
            ng.nodes.remove(item)
    return axes


def _live_collision(node, link, geometry, radius, has_center, clothing, face, has_crown):
    """Append stateless outside-in ray tests and a scalar envelope per strand."""
    # Lay out each pass from left to right. Keep the Repeat Zone body isolated
    # from the ray fields so only the inexpensive scalar blur is iterated.
    left = 2340

    def make(kind, col, row, **settings):
        n = node(kind, left + 210 * col, 320 - 275 * row)
        for key, value in settings.items():
            setattr(n, key, value)
        return n

    def plug(value, socket):
        if isinstance(value, bpy.types.NodeSocket):
            link(value, socket)
        else:
            socket.default_value = value

    def math(op, a, b, col, row):
        n = make("ShaderNodeMath", col, row, operation=op)
        plug(a, n.inputs[0])
        plug(b, n.inputs[1])
        return n.outputs[0]

    def vec(op, a, b, col, row):
        n = make("ShaderNodeVectorMath", col, row, operation=op)
        plug(a, n.inputs[0])
        if b is not None:
            plug(b, n.inputs["Scale"] if op == "SCALE" else n.inputs[1])
        return n.outputs["Value" if op == "LENGTH" else "Vector"]

    def boolean(op, a, b, col, row):
        n = make("FunctionNodeBooleanMath", col, row, operation=op)
        link(a, n.inputs[0])
        if b is not None:
            link(b, n.inputs[1])
        return n.outputs[0]

    def switch(kind, condition, off, on, col, row):
        n = make("GeometryNodeSwitch", col, row, input_type=kind)
        link(condition, n.inputs["Switch"])
        plug(off, n.inputs["False"])
        plug(on, n.inputs["True"])
        return n.outputs[0]

    def ramp(value, start, end, col, row):
        n = make("ShaderNodeMapRange", col, row, interpolation_type="SMOOTHSTEP", clamp=True)
        link(value, n.inputs["Value"])
        n.inputs["From Min"].default_value = start
        n.inputs["From Max"].default_value = end
        n.inputs["To Min"].default_value = 0.
        n.inputs["To Max"].default_value = 1.
        return n.outputs["Result"]

    def rotate(vector, rotation, col, row):
        n = make("FunctionNodeRotateVector", col, row)
        plug(vector, n.inputs["Vector"])
        link(rotation, n.inputs["Rotation"])
        return n.outputs["Vector"]

    def neighbour(index, value, kind, fallback, col, row):
        sample = make("GeometryNodeFieldAtIndex", col, row, domain="POINT", data_type=kind)
        link(index.outputs["Point Index"], sample.inputs["Index"])
        link(value, sample.inputs["Value"])
        return switch("VECTOR" if kind == "FLOAT_VECTOR" else "FLOAT",
                      index.outputs["Is Valid Offset"], fallback, sample.outputs["Value"], col+1, row)

    def named(name, col, row, kind="FLOAT"):
        n = make("GeometryNodeInputNamedAttribute", col, row, data_type=kind)
        n.inputs["Name"].default_value = name
        return n.outputs["Attribute"]

    def store(geo, name, value, col):
        n = make("GeometryNodeStoreNamedAttribute", col, 0, data_type="FLOAT", domain="POINT")
        link(geo, n.inputs["Geometry"])
        n.inputs["Name"].default_value = name
        link(value, n.inputs["Value"])
        return n.outputs["Geometry"]

    def blur(value, iterations, weight, col, row):
        n = make("GeometryNodeBlurAttribute", col, row, data_type="FLOAT")
        link(value, n.inputs["Value"])
        n.inputs["Iterations"].default_value = iterations
        n.inputs["Weight"].default_value = weight
        return n.outputs["Value"]

    inputs = make("NodeGroupInput", 0, 2).outputs
    viewport = make("GeometryNodeIsViewport", 0, -1).outputs[0]
    render = boolean("NOT", viewport, None, 1, -1)
    allowed = boolean("OR", inputs["Viewport Collision"], render, 2, -1)
    run = boolean("AND", inputs["Live Collision"], allowed, 3, -1)
    position = make("GeometryNodeInputPosition", 0, 1).outputs[0]
    factor = make("GeometryNodeSplineParameter", 0, 5).outputs["Factor"]
    strand_radius = make("GeometryNodeInputRadius", 0, 6).outputs[0]
    gap = math("ADD", inputs["Collision Clearance"], strand_radius, 1, 6)
    front_limit = -.03 * radius
    rel = local = position
    if has_center:
        head = make("GeometryNodeObjectInfo", 1, 2, transform_space="RELATIVE")
        link(inputs["Head Center"], head.inputs["Object"])
        rel = vec("SUBTRACT", position, head.outputs["Location"], 2, 1)
        inverse = make("FunctionNodeInvertRotation", 2, 3)
        link(head.outputs["Rotation"], inverse.inputs["Rotation"])
        local = rotate(rel, inverse.outputs["Rotation"], 3, 3)
    xyz = make("ShaderNodeSeparateXYZ", 4, 3)
    link(local, xyz.inputs[0])
    root_ramp = ramp(factor, .06, .24, 3, 5)
    if has_crown:
        crown = named("is_crown", 3, 7, "BOOLEAN")
        ordinary = boolean("NOT", crown, None, 4, 7)
        root_ramp = math("MULTIPLY", root_ramp, ordinary, 5, 6)

    # These fields resolve against the geometry entering each pass, including
    # any garment correction already applied before the face rays.
    forward = make("GeometryNodeOffsetPointInCurve", 4, 1)
    forward.inputs["Offset"].default_value = 1
    backward = make("GeometryNodeOffsetPointInCurve", 4, 2)
    backward.inputs["Offset"].default_value = -1
    next_p = neighbour(forward, position, "FLOAT_VECTOR", position, 5, 1)
    midpoint = vec("SCALE", vec("ADD", position, next_p, 7, 1), .5, 8, 1)

    def radial_direction(geo):
        flat = vec("MULTIPLY", rel, (1., 1., 0.), 5, 4)
        lower = math("GREATER_THAN", factor, .45, 5, 8)
        root = math("LESS_THAN", factor, .15, 5, 9)
        bias = math("MULTIPLY", root, .25, 6, 9)
        weight = math("ADD", lower, bias, 7, 8)
        weighted = vec("SCALE", flat, weight, 8, 6)
        # Force the product to be evaluated at points *before* averaging.
        # Otherwise Factor itself would be evaluated on the spline domain.
        for col, domain in ((9, "POINT"), (10, "CURVE")):
            field = make("GeometryNodeFieldOnDomain", col, 6, domain=domain, data_type="FLOAT_VECTOR")
            link(weighted, field.inputs["Value"])
            weighted = field.outputs["Value"]
        length = vec("LENGTH", weighted, None, 11, 6)
        short = math("LESS_THAN", length, 1.e-5, 12, 6)
        unit = vec("NORMALIZE", weighted, None, 11, 7)
        direction = switch("VECTOR", short, unit, (0., 1., 0.), 13, 6)
        capture = make("GeometryNodeCaptureAttribute", 14, 0, domain="CURVE")
        capture.capture_items.new("VECTOR", name="Outward")
        link(geo, capture.inputs["Geometry"])
        link(direction, capture.inputs["Outward"])
        return capture.outputs["Geometry"], capture.outputs["Outward"]

    def solve(geo, target, direction, *, facial):
        nonlocal left
        far = 2. * radius if facial else max(.35, 3.8 * radius)
        limit = .35 * radius if facial else max(.10, 1.35 * radius)
        # Reserve chord-to-arc clearance before diffusing the ray deficits.
        clear = math("ADD", gap, .0015 if facial else .0022, 0, 6)
        delta = vec("SCALE", direction, far, 0, 1)
        inward = vec("SCALE", direction, -1., 0, 2)
        distance = math("ADD", clear, far, 0, 3)
        coord = xyz.outputs["Y" if facial else "Z"]
        next_coord = neighbour(forward, coord, "FLOAT", coord, 0, 7)
        mid_coord = math("MULTIPLY", math("ADD", coord, next_coord, 2, 7), .5, 3, 7)

        def ray_deficit(query, level, row):
            origin = vec("ADD", query, delta, 1, row)
            ray = make("GeometryNodeRaycast", 2, row)
            ray.label = "Knot" if row == 1 else "Midpoint"
            link(target, ray.inputs["Target Geometry"])
            link(origin, ray.inputs["Source Position"])
            link(inward, ray.inputs["Ray Direction"])
            link(distance, ray.inputs["Ray Length"])
            depth = math("SUBTRACT", distance, ray.outputs["Hit Distance"], 3, row)
            positive = math("MAXIMUM", depth, 0., 4, row)
            bounded = math("MINIMUM", positive, limit, 5, row)
            hit = switch("FLOAT", ray.outputs["Is Hit"], 0., bounded, 6, row)
            if facial:
                mask = math("LESS_THAN", level, front_limit, 5, row+1)
            else:
                below = math("SUBTRACT", inputs["Collision Ceiling Z"], level, 4, row+1)
                mask = ramp(below, 0., max(.018, .24 * radius), 5, row+1)
            return math("MULTIPLY", hit, mask, 7, row)

        knot = ray_deficit(position, coord, 1)
        mid = ray_deficit(midpoint, mid_coord, 4)
        prev = neighbour(backward, mid, "FLOAT", 0., 8, 5)
        both = math("MAXIMUM", mid, prev, 10, 4)
        raw = math("MAXIMUM", knot, both, 11, 1)
        if not facial:
            # Give a peak one supporting knot on either side. Otherwise the
            # final two blur passes can cut across a narrow garment edge.
            before = neighbour(backward, raw, "FLOAT", 0., 12, 2)
            after = neighbour(forward, raw, "FLOAT", 0., 12, 4)
            support = math("MAXIMUM", before, after, 14, 2)
            raw = math("MAXIMUM", raw, support, 15, 1)
            left += 4 * 210

        # Snapshot both point fields on the geometry carried through the zone.
        # Each iteration diffuses outwards but cannot undercut the ray deficit.
        initial = store(geo, "_c2s_uraw", raw, 12)
        initial = store(initial, "_c2s_u", named("_c2s_uraw", 12, 2), 13)
        start = make("GeometryNodeRepeatInput", 14, 0)
        end = make("GeometryNodeRepeatOutput", 19, 0)
        start.pair_with_output(end)
        end.label = "Face envelope" if facial else "Clothing envelope"
        start.inputs["Iterations"].default_value = 8 if facial else 12
        link(initial, start.inputs["Geometry"])
        smooth = blur(named("_c2s_u", 15, 1), 2, .85, 16, 1)
        envelope = math("MAXIMUM", named("_c2s_uraw", 16, 2), smooth, 17, 1)
        updated = store(start.outputs["Geometry"], "_c2s_u", envelope, 18)
        link(updated, end.inputs["Geometry"])

        # Keep the raw floor inside the zone. Reapplying it here would restore
        # a sharp step where a ray crosses the edge of an open garment.
        polished = blur(named("_c2s_u", 20, 1), 1 if facial else 2,
                        .5 if facial else .55, 21, 1)
        magnitude = math("MULTIPLY", polished, root_ramp, 23, 1)
        ends = make("GeometryNodeCurveEndpointSelection", 20, 3)
        ends.inputs["Start Size"].default_value = 4 if facial else 2
        ends.inputs["End Size"].default_value = 0
        movable = boolean("NOT", ends.outputs[0], None, 21, 3)
        if facial:
            # Prevent even the tail of the blur from reaching behind the face.
            front = math("LESS_THAN", coord, front_limit, 21, 4)
            movable = boolean("AND", movable, front, 22, 3)
            # Fade the push at the temple. A binary cutoff alone can put the
            # entire facial offset on one side of a single short segment.
            fade = ramp(coord, front_limit, -.55 * radius, 22, 5)
            magnitude = math("MULTIPLY", magnitude, fade, 23, 3)
        push = make("GeometryNodeSetPosition", 25, 0)
        push.label = "Face clearance" if facial else "Clothing clearance"
        link(end.outputs["Geometry"], push.inputs["Geometry"])
        link(movable, push.inputs["Selection"])
        link(vec("SCALE", direction, magnitude, 24, 1), push.inputs["Offset"])
        result = push.outputs["Geometry"]
        for col, key in enumerate(("_c2s_u", "_c2s_uraw"), 26):
            remove = make("GeometryNodeRemoveAttribute", col, 0)
            remove.inputs["Name"].default_value = key
            link(result, remove.inputs["Geometry"])
            result = remove.outputs["Geometry"]
        left += 28 * 210
        return result

    original = geometry
    if clothing:
        group = make("GeometryNodeCollectionInfo", 10, -2, transform_space="RELATIVE")
        link(inputs["Body / Clothing"], group.inputs["Collection"])
        group.inputs["Separate Children"].default_value = False
        group.inputs["Reset Children"].default_value = False
        realize = make("GeometryNodeRealizeInstances", 11, -2)
        link(group.outputs["Instances"], realize.inputs["Geometry"])
        geometry, radial = radial_direction(geometry)
        left += 15 * 210
        geometry = solve(geometry, realize.outputs["Geometry"], radial, facial=False)
    else:
        left += 9 * 210
    if face:
        collider = make("GeometryNodeObjectInfo", 0, -2, transform_space="RELATIVE")
        link(inputs["Head Collider"], collider.inputs["Object"])
        front = (0., -1., 0.)
        if has_center:
            front = rotate(front, head.outputs["Rotation"], 0, 5)
        geometry = solve(geometry, collider.outputs["Geometry"], front, facial=True)
    # A single lazy switch bypasses both expensive branches in the viewport.
    return switch("GEOMETRY", run, original, geometry, 0, 0), left + 210
