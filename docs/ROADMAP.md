# Card2Strand roadmap

English | [简体中文](ROADMAP.zh-CN.md)

The current release is **v2.7.0**. See the [user guide](USER_GUIDE.md) for available controls and the [verification report](VERIFICATION.md) for tested behavior.

## Completed milestones

| Release | Shipped capabilities |
| --- | --- |
| v2.0 | Next Gen isoline tracing, secondary locks and native Surface Follow binding alongside the Classic static generator. |
| v2.1 | Head-relative card filtering, regional strand budgets, accent reserve and an optional generated crown. |
| v2.2 | Editable guides, bind-pose clearance, intersection checks and pigment calibration. |
| v2.3 | Crown bridges, ponytail gathering, rear gap filling and a separate three-ply braid object. |
| v2.4 | Feathered crown edges, temple hairline shaping, tail fullness, tip curl and braid variation. |
| v2.5 | Multi-material sampling, local crown and braid color, radius-aware clearance, scale and mirror handling, and a window light reference. |
| v2.6 | Shoulder drape, live Geometry Nodes collision, deformable braid spines and sampled frame-range audits. |
| v2.7.0 | Vectorized analysis and bind checks, broader support for short cuts, curls, segmented back locks, multiple tails and paired braids, plus procedural archetype tests. |

## Planned Future Release — v3.0 (Roadmap / Not Yet Implemented)

**v3.0 is planned future work. None of the features below are part of v2.7.0.** The focus is Blender-native authoring and inspection, Cycles rendering and curve interchange. These proposals have no committed release date.

### Managing multiple characters

- Split long sections into collapsible Blender sub-panels using `bl_parent_id`.
- Store a JSON recipe on each generated `CURVES` object. **Load Recipe from Active Hair** would restore the selected groom's settings so an artist could switch characters without re-entering them.
- Provide built-in style and compatibility presets and support JSON import and export.
- Improve wrapping of Chinese, Japanese and Korean status text and audit translations across the full interface.

### 3D Viewport diagnostics

- Preview card classifications in color before generation so artists can inspect excluded islands.
- Offer an optional gizmo overlay for the head frame and height bounds.
- Highlight intersecting strands through a curve attribute so artists can locate the crossings counted by an audit.

### Native curve exchange

- Export main hair and braid together as paired or merged Alembic output, with round-trip verification of both components. In v2.7.0, export and verify each object separately.
- Add Blender-native USD hair curves export.

**Out of scope for v3.0** — UE5 Groom Alembic export. The interchange targets are standard Alembic and Blender USD curves, with Blender Cycles as the native rendering workflow.
