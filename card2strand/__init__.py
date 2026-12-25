"""Card2Strand Hair Generator — Blender 4.2+ Extension & Legacy Add-on.

Converts anime/game hair-card meshes (including double-sided solid locks and
90-degree rotated UV atlas islands) into volumetric 3D Blender CURVES with
zero third-party Python dependencies.
"""
from __future__ import annotations

try:
    import bpy
    from bpy.props import PointerProperty
except ImportError:  # pragma: no cover - allows importing card2strand.core outside Blender
    bpy = None
    PointerProperty = None

# Legacy bl_info fallback for Blender installations loading directly from scripts/addons/
bl_info = {
    "name": "Card2Strand Hair Generator",
    "author": "prsk",
    "version": (1, 0, 0),
    "blender": (4, 2, 0),
    "location": "View3D > Sidebar > Card2Strand",
    "description": "Convert hair-card meshes into volumetric 3D hair curves with UV color sampling & Alembic export",
    "category": "Object",
}


def register() -> None:
    if bpy is None:
        raise RuntimeError("Card2Strand register() requires running inside Blender.")
    from . import operators, properties, ui
    from .translations import TRANSLATIONS

    bpy.app.translations.register(__package__, TRANSLATIONS)
    for cls in (properties.Card2StrandSettings, *operators.CLASSES, *ui.CLASSES):
        bpy.utils.register_class(cls)
    bpy.types.Scene.card2strand = PointerProperty(type=properties.Card2StrandSettings)


def unregister() -> None:
    if bpy is None:
        return
    from . import operators, properties, ui

    bpy.app.translations.unregister(__package__)
    if hasattr(bpy.types.Scene, "card2strand"):
        del bpy.types.Scene.card2strand
    for cls in reversed((properties.Card2StrandSettings, *operators.CLASSES, *ui.CLASSES)):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()
