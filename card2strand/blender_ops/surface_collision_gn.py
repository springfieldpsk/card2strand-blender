"""Geometry Nodes live collision pass and modifier input helpers."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import bpy


def _set_input(mod: bpy.types.NodesModifier, identifier: str, value: Any) -> None:
    if hasattr(mod, "properties") and hasattr(mod.properties, "inputs"):
        getattr(mod.properties.inputs, identifier).value = value
    else:
        mod[identifier] = value


def set_live_collision_enabled(curves_obj: bpy.types.Object, enabled: bool) -> None:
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


@dataclass
class _CollisionContext:
    inputs: Any
    run: bpy.types.NodeSocket
    position: bpy.types.NodeSocket
    factor: bpy.types.NodeSocket
    gap: bpy.types.NodeSocket
    front_limit: float
    rel: bpy.types.NodeSocket
    xyz: bpy.types.Node
    root_ramp: bpy.types.NodeSocket
    forward: bpy.types.Node
    backward: bpy.types.Node
    midpoint: bpy.types.NodeSocket
    head_rotation: bpy.types.NodeSocket | None


class _CollisionGraphBuilder:
    """Append stateless outside-in ray tests and a scalar envelope per strand."""

    def __init__(
        self, node: Callable[..., bpy.types.Node], link: Callable[..., Any],
        radius: float, has_center: bool, clothing: bool, face: bool, has_crown: bool,
    ) -> None:
        # Lay out each pass from left to right. Keep the Repeat Zone body isolated
        # from the ray fields so only the inexpensive scalar blur is iterated.
        self._node, self._link, self.left = node, link, 2340
        self.radius, self.has_center = radius, has_center
        self.clothing, self.face, self.has_crown = clothing, face, has_crown

    def make(self, kind: str, col: float, row: float, **settings: Any) -> bpy.types.Node:
        n = self._node(kind, self.left + 210 * col, 320 - 275 * row)
        for key, value in settings.items():
            setattr(n, key, value)
        return n

    def plug(self, value: Any, socket: bpy.types.NodeSocket) -> None:
        if isinstance(value, bpy.types.NodeSocket):
            self._link(value, socket)
        else:
            socket.default_value = value

    def math(self, op: str, a: Any, b: Any, col: float, row: float) -> bpy.types.NodeSocket:
        n = self.make("ShaderNodeMath", col, row, operation=op)
        self.plug(a, n.inputs[0])
        self.plug(b, n.inputs[1])
        return n.outputs[0]

    def vec(self, op: str, a: Any, b: Any, col: float, row: float) -> bpy.types.NodeSocket:
        n = self.make("ShaderNodeVectorMath", col, row, operation=op)
        self.plug(a, n.inputs[0])
        if b is not None:
            self.plug(b, n.inputs["Scale"] if op == "SCALE" else n.inputs[1])
        return n.outputs["Value" if op == "LENGTH" else "Vector"]

    def boolean(self, op: str, a: Any, b: Any, col: float, row: float) -> bpy.types.NodeSocket:
        n = self.make("FunctionNodeBooleanMath", col, row, operation=op)
        self._link(a, n.inputs[0])
        if b is not None:
            self._link(b, n.inputs[1])
        return n.outputs[0]

    def switch(self, kind: str, cond: Any, off: Any, on: Any, col: float, row: float) -> bpy.types.NodeSocket:
        n = self.make("GeometryNodeSwitch", col, row, input_type=kind)
        self._link(cond, n.inputs["Switch"])
        self.plug(off, n.inputs["False"])
        self.plug(on, n.inputs["True"])
        return n.outputs[0]

    def ramp(self, value: Any, start: float, end: float, col: float, row: float) -> bpy.types.NodeSocket:
        n = self.make("ShaderNodeMapRange", col, row, interpolation_type="SMOOTHSTEP", clamp=True)
        self._link(value, n.inputs["Value"])
        n.inputs["From Min"].default_value, n.inputs["From Max"].default_value = start, end
        n.inputs["To Min"].default_value, n.inputs["To Max"].default_value = 0.0, 1.0
        return n.outputs["Result"]

    def rotate(self, vector: Any, rotation: Any, col: float, row: float) -> bpy.types.NodeSocket:
        n = self.make("FunctionNodeRotateVector", col, row)
        self.plug(vector, n.inputs["Vector"])
        self._link(rotation, n.inputs["Rotation"])
        return n.outputs["Vector"]

    def neighbour(
        self, index: bpy.types.Node, value: Any, kind: str, fallback: Any, col: float, row: float
    ) -> bpy.types.NodeSocket:
        sample = self.make("GeometryNodeFieldAtIndex", col, row, domain="POINT", data_type=kind)
        self._link(index.outputs["Point Index"], sample.inputs["Index"])
        self._link(value, sample.inputs["Value"])
        sw = "VECTOR" if kind == "FLOAT_VECTOR" else "FLOAT"
        return self.switch(
            sw, index.outputs["Is Valid Offset"], fallback, sample.outputs["Value"], col + 1, row
        )

    def named(self, name: str, col: float, row: float, kind: str = "FLOAT") -> bpy.types.NodeSocket:
        n = self.make("GeometryNodeInputNamedAttribute", col, row, data_type=kind)
        n.inputs["Name"].default_value = name
        return n.outputs["Attribute"]

    def store(self, geo: Any, name: str, value: Any, col: float) -> bpy.types.NodeSocket:
        n = self.make("GeometryNodeStoreNamedAttribute", col, 0, data_type="FLOAT", domain="POINT")
        self._link(geo, n.inputs["Geometry"])
        n.inputs["Name"].default_value = name
        self._link(value, n.inputs["Value"])
        return n.outputs["Geometry"]

    def blur(
        self, value: Any, iterations: int, weight: float, col: float, row: float
    ) -> bpy.types.NodeSocket:
        n = self.make("GeometryNodeBlurAttribute", col, row, data_type="FLOAT")
        self._link(value, n.inputs["Value"])
        n.inputs["Iterations"].default_value = iterations
        n.inputs["Weight"].default_value = weight
        return n.outputs["Value"]

    def _build_context(self) -> _CollisionContext:
        inputs = self.make("NodeGroupInput", 0, 2).outputs
        viewport = self.make("GeometryNodeIsViewport", 0, -1).outputs[0]
        render = self.boolean("NOT", viewport, None, 1, -1)
        allowed = self.boolean("OR", inputs["Viewport Collision"], render, 2, -1)
        run = self.boolean("AND", inputs["Live Collision"], allowed, 3, -1)
        position = self.make("GeometryNodeInputPosition", 0, 1).outputs[0]
        factor = self.make("GeometryNodeSplineParameter", 0, 5).outputs["Factor"]
        strand_radius = self.make("GeometryNodeInputRadius", 0, 6).outputs[0]
        gap = self.math("ADD", inputs["Collision Clearance"], strand_radius, 1, 6)
        front_limit = -0.03 * self.radius
        rel = local = position
        head_rotation = None
        if self.has_center:
            head = self.make("GeometryNodeObjectInfo", 1, 2, transform_space="RELATIVE")
            self._link(inputs["Head Center"], head.inputs["Object"])
            rel = self.vec("SUBTRACT", position, head.outputs["Location"], 2, 1)
            inverse = self.make("FunctionNodeInvertRotation", 2, 3)
            self._link(head.outputs["Rotation"], inverse.inputs["Rotation"])
            local = self.rotate(rel, inverse.outputs["Rotation"], 3, 3)
            head_rotation = head.outputs["Rotation"]
        xyz = self.make("ShaderNodeSeparateXYZ", 4, 3)
        self._link(local, xyz.inputs[0])
        root_ramp = self.ramp(factor, 0.06, 0.24, 3, 5)
        if self.has_crown:
            crown = self.named("is_crown", 3, 7, "BOOLEAN")
            ordinary = self.boolean("NOT", crown, None, 4, 7)
            root_ramp = self.math("MULTIPLY", root_ramp, ordinary, 5, 6)

        # These fields resolve against the geometry entering each pass, including
        # any garment correction already applied before the face rays.
        forward = self.make("GeometryNodeOffsetPointInCurve", 4, 1)
        forward.inputs["Offset"].default_value = 1
        backward = self.make("GeometryNodeOffsetPointInCurve", 4, 2)
        backward.inputs["Offset"].default_value = -1
        next_p = self.neighbour(forward, position, "FLOAT_VECTOR", position, 5, 1)
        midpoint = self.vec("SCALE", self.vec("ADD", position, next_p, 7, 1), 0.5, 8, 1)
        return _CollisionContext(
            inputs=inputs, run=run, position=position, factor=factor, gap=gap,
            front_limit=front_limit, rel=rel, xyz=xyz, root_ramp=root_ramp,
            forward=forward, backward=backward, midpoint=midpoint, head_rotation=head_rotation,
        )

    def _radial_direction(
        self, geo: bpy.types.NodeSocket, rel: bpy.types.NodeSocket, factor: bpy.types.NodeSocket
    ) -> tuple[bpy.types.NodeSocket, bpy.types.NodeSocket]:
        flat = self.vec("MULTIPLY", rel, (1.0, 1.0, 0.0), 5, 4)
        lower = self.math("GREATER_THAN", factor, 0.45, 5, 8)
        root = self.math("LESS_THAN", factor, 0.15, 5, 9)
        bias = self.math("MULTIPLY", root, 0.25, 6, 9)
        weight = self.math("ADD", lower, bias, 7, 8)
        weighted = self.vec("SCALE", flat, weight, 8, 6)
        # Force the product to be evaluated at points *before* averaging.
        # Otherwise Factor itself would be evaluated on the spline domain.
        for col, domain in ((9, "POINT"), (10, "CURVE")):
            field = self.make("GeometryNodeFieldOnDomain", col, 6, domain=domain, data_type="FLOAT_VECTOR")
            self._link(weighted, field.inputs["Value"])
            weighted = field.outputs["Value"]
        length = self.vec("LENGTH", weighted, None, 11, 6)
        short = self.math("LESS_THAN", length, 1.0e-5, 12, 6)
        unit = self.vec("NORMALIZE", weighted, None, 11, 7)
        direction = self.switch("VECTOR", short, unit, (0.0, 1.0, 0.0), 13, 6)
        capture = self.make("GeometryNodeCaptureAttribute", 14, 0, domain="CURVE")
        capture.capture_items.new("VECTOR", name="Outward")
        self._link(geo, capture.inputs["Geometry"])
        self._link(direction, capture.inputs["Outward"])
        return capture.outputs["Geometry"], capture.outputs["Outward"]

    def _ray_deficit(
        self, ctx: _CollisionContext, target: Any, query: Any, level: Any,
        delta: Any, inward: Any, distance: Any, limit: float, *, facial: bool, row: int,
    ) -> bpy.types.NodeSocket:
        origin = self.vec("ADD", query, delta, 1, row)
        ray = self.make("GeometryNodeRaycast", 2, row)
        ray.label = "Knot" if row == 1 else "Midpoint"
        self._link(target, ray.inputs["Target Geometry"])
        self._link(origin, ray.inputs["Source Position"])
        self._link(inward, ray.inputs["Ray Direction"])
        self._link(distance, ray.inputs["Ray Length"])
        depth = self.math("SUBTRACT", distance, ray.outputs["Hit Distance"], 3, row)
        positive = self.math("MAXIMUM", depth, 0.0, 4, row)
        bounded = self.math("MINIMUM", positive, limit, 5, row)
        hit = self.switch("FLOAT", ray.outputs["Is Hit"], 0.0, bounded, 6, row)
        if facial:
            mask = self.math("LESS_THAN", level, ctx.front_limit, 5, row + 1)
        else:
            below = self.math("SUBTRACT", ctx.inputs["Collision Ceiling Z"], level, 4, row + 1)
            mask = self.ramp(below, 0.0, max(0.018, 0.24 * self.radius), 5, row + 1)
        return self.math("MULTIPLY", hit, mask, 7, row)

    def _solve(
        self, geo: Any, target: Any, direction: Any, ctx: _CollisionContext, *, facial: bool
    ) -> bpy.types.NodeSocket:
        far = 2.0 * self.radius if facial else max(0.35, 3.8 * self.radius)
        limit = 0.35 * self.radius if facial else max(0.10, 1.35 * self.radius)
        # Reserve chord-to-arc clearance before diffusing the ray deficits.
        clear = self.math("ADD", ctx.gap, 0.0015 if facial else 0.0022, 0, 6)
        delta = self.vec("SCALE", direction, far, 0, 1)
        inward = self.vec("SCALE", direction, -1.0, 0, 2)
        distance = self.math("ADD", clear, far, 0, 3)
        coord = ctx.xyz.outputs["Y" if facial else "Z"]
        next_coord = self.neighbour(ctx.forward, coord, "FLOAT", coord, 0, 7)
        mid_coord = self.math("MULTIPLY", self.math("ADD", coord, next_coord, 2, 7), 0.5, 3, 7)

        knot = self._ray_deficit(
            ctx, target, ctx.position, coord, delta, inward, distance, limit, facial=facial, row=1
        )
        mid = self._ray_deficit(
            ctx, target, ctx.midpoint, mid_coord, delta, inward, distance, limit, facial=facial, row=4
        )
        prev = self.neighbour(ctx.backward, mid, "FLOAT", 0.0, 8, 5)
        both = self.math("MAXIMUM", mid, prev, 10, 4)
        raw = self.math("MAXIMUM", knot, both, 11, 1)
        if not facial:
            # Give a peak one supporting knot on either side. Otherwise the
            # final two blur passes can cut across a narrow garment edge.
            before = self.neighbour(ctx.backward, raw, "FLOAT", 0.0, 12, 2)
            after = self.neighbour(ctx.forward, raw, "FLOAT", 0.0, 12, 4)
            support = self.math("MAXIMUM", before, after, 14, 2)
            raw = self.math("MAXIMUM", raw, support, 15, 1)
            self.left += 4 * 210

        # Snapshot both point fields on the geometry carried through the zone.
        # Each iteration diffuses outwards but cannot undercut the ray deficit.
        initial = self.store(geo, "_c2s_uraw", raw, 12)
        initial = self.store(initial, "_c2s_u", self.named("_c2s_uraw", 12, 2), 13)
        start = self.make("GeometryNodeRepeatInput", 14, 0)
        end = self.make("GeometryNodeRepeatOutput", 19, 0)
        start.pair_with_output(end)
        end.label = "Face envelope" if facial else "Clothing envelope"
        start.inputs["Iterations"].default_value = 8 if facial else 12
        self._link(initial, start.inputs["Geometry"])
        smooth = self.blur(self.named("_c2s_u", 15, 1), 2, 0.85, 16, 1)
        envelope = self.math("MAXIMUM", self.named("_c2s_uraw", 16, 2), smooth, 17, 1)
        updated = self.store(start.outputs["Geometry"], "_c2s_u", envelope, 18)
        self._link(updated, end.inputs["Geometry"])

        # Keep the raw floor inside the zone. Reapplying it here would restore
        # a sharp step where a ray crosses the edge of an open garment.
        polished = self.blur(self.named("_c2s_u", 20, 1), 1 if facial else 2, 0.5 if facial else 0.55, 21, 1)
        magnitude = self.math("MULTIPLY", polished, ctx.root_ramp, 23, 1)
        ends = self.make("GeometryNodeCurveEndpointSelection", 20, 3)
        ends.inputs["Start Size"].default_value = 4 if facial else 2
        ends.inputs["End Size"].default_value = 0
        movable = self.boolean("NOT", ends.outputs[0], None, 21, 3)
        if facial:
            # Prevent even the tail of the blur from reaching behind the face.
            front = self.math("LESS_THAN", coord, ctx.front_limit, 21, 4)
            movable = self.boolean("AND", movable, front, 22, 3)
            # Fade the push at the temple. A binary cutoff alone can put the
            # entire facial offset on one side of a single short segment.
            fade = self.ramp(coord, ctx.front_limit, -0.55 * self.radius, 22, 5)
            magnitude = self.math("MULTIPLY", magnitude, fade, 23, 3)
        push = self.make("GeometryNodeSetPosition", 25, 0)
        push.label = "Face clearance" if facial else "Clothing clearance"
        self._link(end.outputs["Geometry"], push.inputs["Geometry"])
        self._link(movable, push.inputs["Selection"])
        self._link(self.vec("SCALE", direction, magnitude, 24, 1), push.inputs["Offset"])
        result = push.outputs["Geometry"]
        for col, key in enumerate(("_c2s_u", "_c2s_uraw"), 26):
            remove = self.make("GeometryNodeRemoveAttribute", col, 0)
            remove.inputs["Name"].default_value = key
            self._link(result, remove.inputs["Geometry"])
            result = remove.outputs["Geometry"]
        self.left += 28 * 210
        return result

    def build(self, geometry: bpy.types.NodeSocket) -> tuple[bpy.types.NodeSocket, int]:
        ctx = self._build_context()
        original = geometry
        if self.clothing:
            group = self.make("GeometryNodeCollectionInfo", 10, -2, transform_space="RELATIVE")
            self._link(ctx.inputs["Body / Clothing"], group.inputs["Collection"])
            group.inputs["Separate Children"].default_value = False
            group.inputs["Reset Children"].default_value = False
            realize = self.make("GeometryNodeRealizeInstances", 11, -2)
            self._link(group.outputs["Instances"], realize.inputs["Geometry"])
            geometry, radial = self._radial_direction(geometry, ctx.rel, ctx.factor)
            self.left += 15 * 210
            geometry = self._solve(geometry, realize.outputs["Geometry"], radial, ctx, facial=False)
        else:
            self.left += 9 * 210
        if self.face:
            collider = self.make("GeometryNodeObjectInfo", 0, -2, transform_space="RELATIVE")
            self._link(ctx.inputs["Head Collider"], collider.inputs["Object"])
            front: Any = (0.0, -1.0, 0.0)
            if ctx.head_rotation is not None:
                front = self.rotate(front, ctx.head_rotation, 0, 5)
            geometry = self._solve(geometry, collider.outputs["Geometry"], front, ctx, facial=True)
        # A single lazy switch bypasses both expensive branches in the viewport.
        return self.switch("GEOMETRY", ctx.run, original, geometry, 0, 0), self.left + 210


def _live_collision(
    node: Callable[..., bpy.types.Node], link: Callable[..., Any], geometry: bpy.types.NodeSocket,
    radius: float, has_center: bool, clothing: bool, face: bool, has_crown: bool,
) -> tuple[bpy.types.NodeSocket, int]:
    """Append stateless outside-in ray tests and a scalar envelope per strand."""
    return _CollisionGraphBuilder(node, link, radius, has_center, clothing, face, has_crown).build(geometry)
