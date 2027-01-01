"""Import and create editable Blender Curve guides in world coordinates."""
from __future__ import annotations

from typing import Any

import bpy
from mathutils.geometry import interpolate_bezier
import numpy as np

from ..core.guides import mean_guides, resample


def read_guides(
    obj: bpy.types.Object | None, center: np.ndarray, rotation: np.ndarray
) -> list[np.ndarray]:
    if obj is None or obj.type != 'CURVE':
        raise ValueError("Choose an open Curve object for guides.")
    obj = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    paths = []
    matrix = np.array(obj.matrix_world)
    for spline in obj.data.splines:
        if spline.use_cyclic_u or spline.type not in {'POLY', 'BEZIER'}:
            raise ValueError("Guides must be open Poly or Bezier splines, drawn root to tip.")
        if spline.type == 'BEZIER':
            knots = spline.bezier_points
            path: list[Any] = []
            for a, b in zip(knots, list(knots)[1:]):
                span = interpolate_bezier(a.co, a.handle_right, b.handle_left, b.co, 13)
                path.extend(span[1:] if path else span)
        else:
            path = [p.co[:3] for p in spline.points]
        if len(path) < 2:
            raise ValueError("Each guide needs at least two points.")
        paths.append((np.array(path) @ matrix[:3, :3].T + matrix[:3, 3] - center) @ rotation)
    if not paths:
        raise ValueError("The guide object is empty.")
    return paths


def editable_guides(
    obj: bpy.types.Object,
    positions: np.ndarray,
    bundles: np.ndarray,
    collection: bpy.types.Collection,
    maximum: int = 48,
) -> bpy.types.Object:
    paths, _, sizes = mean_guides(positions, bundles)
    # Cover distinct locks first, with distance measured at both ends.
    take = [int(np.argmax(sizes))]
    distance = np.full(len(paths), np.inf)
    for _ in range(min(maximum, len(paths))-1):
        d = paths[:, [0, -1]] - paths[take[-1], [0, -1]]
        distance = np.minimum(distance, (d*d).sum((1, 2)))
        if distance.max() < 1.e-10:
            break
        take.append(int(distance.argmax()))
    sampled = [resample(paths[j], 10) for j in take]
    data = bpy.data.curves.new(obj.name+" • Guides", "CURVE")
    data.dimensions = "3D"
    for path in sampled:
        poly = data.splines.new("POLY")
        poly.points.add(len(path)-1)
        for point, xyz in zip(poly.points, path):
            point.co = (*xyz, 1.)
    guides = bpy.data.objects.new(data.name, data)
    collection.objects.link(guides)
    guides.matrix_world = obj.matrix_world
    guides.hide_render = True
    guides.show_in_front = True
    return guides
