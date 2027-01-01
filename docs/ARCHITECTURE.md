# Architecture and curve data contract

English | [简体中文](ARCHITECTURE.zh-CN.md)

In v2.7.0, Python builds the groom, checks the evaluated result and writes the Blender data-blocks. During playback, the dependency graph evaluates **Hair • Surface Follow** and Cycles reads the stored attributes. The add-on can be disabled after binding. Rebuilding, auditing and invoking the Card2Strand exporter require the add-on.

## Data flow

```mermaid
flowchart LR
    A["Evaluated hair cards"] --> B["Mesh extraction and shell classification"]
    B --> C["Next Gen (head frame and regions)"]
    B --> D["Classic (static scatter)"]
    C --> E["Isolines and triangle anchors"]
    E --> F["Locks, guides and bind clearance"]
    C --> G["Crown and optional braid paths"]
    F --> H["Native hair curves and attributes"]
    G --> H
    H --> I["Geometry Nodes (Surface Follow)"]
    A --> I
    I --> J["Optional live collision (main only)"]
    K["Evaluated colliders"] --> J
    J --> L["Evaluated curves"]
    D --> L
    L --> M["Cycles hair material"]
    L --> N["Alembic export and verification"]
```

The main object holds the traced strands followed by any crown strands. A generated **• Braid** child holds the separate plaits. Classic produces static hair without Surface Follow. The [user guide](USER_GUIDE.md) describes the controls for each path.

## Module map

Paths below are relative to [`card2strand/`](../card2strand/). The package entry point `__init__.py` registers the add-on and scene settings.

### Numerical core

[`core/`](../card2strand/core/) contains 12 algorithm modules plus a package initializer. They use Python and NumPy and must stay importable without `bpy`. Blender objects supplied to image helpers are accessed through their data interfaces.

| Module | Responsibility |
| --- | --- |
| `geometry.py` | Card mesh representation, connectivity, normals, shell pairing, spatial queries and nearest triangles. |
| `isoline.py` | Transverse coordinate selection, bidirectional triangle walks, path orientation, resampling and anchors. |
| `regions.py` | Head estimation, cap and lock classification, low rear chains, accent masks and density allocation. |
| `strand_volume.py` | Secondary locks, transported frames, volume, width and tone variation, bounded projection onto live axes. |
| `fringe_layers.py` | Head-relative tip selection, base, ridge and wisp layers, thickness and shading weights. |
| `guides.py` | Mean lock guides, resampling, combing and bend limits. |
| `silhouette.py` | Tail grouping, gathering, fullness, tip curvature and rear gap filling. |
| `crown.py` | Upper supports, local frame, combed dome, hairline bridges and spatial color sampling. |
| `braid.py` | Band detection, guide fitting, three-ply weaving, crossover easing and spine binding. |
| `color_sampling.py` | Diffuse image discovery, linear RGB extraction, bilinear UV sampling and material-slot lookup. |
| `pigment.py` | Color calibration, preservation of accent hues and pigment estimates for shading. |
| `generator.py` | Classic guide extraction, Halton scatter in elliptical sections, curl, scalp snapping and initial collider push. |

### Blender integration

[`blender_ops/`](../card2strand/blender_ops/) has nine Python files including its initializer. This layer owns Blender-specific data access and evaluation.

| Module | Responsibility |
| --- | --- |
| `__init__.py` | Exposes mesh extraction, curve creation, material and Alembic helpers. |
| `mesh_extract.py` | Reads evaluated meshes, triangulates, transforms to world space and preserves source indices, UVs, fields and slots. |
| `curves_builder.py` | Allocates native `CURVES`, bulk-writes attributes and guards replacement and disposal of generated data. |
| `live_groom.py` | Coordinates tracing, binding, offset checks, crown and braid creation, topology checks and evaluated audits. |
| `surface_follow.py` | Constructs the native Geometry Nodes graph, captures bind axes and implements optional live collision. |
| `guide_curves.py` | Reads open Poly and Bézier splines and creates editable Blender `CURVE` guides. |
| `clearance.py` | Builds collider envelopes, checks crossings and performs bind-time avoidance and shoulder drape. |
| `material_builder.py` | Builds Cycles hair shaders, reflection, transmission and camera-visible window sheen. |
| `alembic_export.py` | Exports evaluated hair, tags animated evaluation temporarily, verifies reimport and restores scene state. |

`properties.py` defines `Card2StrandSettings` on `Scene.card2strand`. `ui.py` draws the 3D Viewport sidebar. `operators.py` resolves targets, runs actions, coordinates range sampling and updates **Last Status**. `translations.py` supplies interface translations. Scene settings are shared across characters in this release.

## Next Gen binding

### Trace and reconstruct the surface

Extract the evaluated mesh and retain the original evaluated vertex index for every split corner. Classify in a head-local frame (+Z up, −Y forward). The reference provides translation and rotation. The estimated or explicit head radius normalizes geometric decisions. Regional weights divide the main budget, and the crown and child braid use additional budgets.

Area-weighted samples seed open isolines of constant U, V or a transverse point field. Walk connected triangles in both directions and resample by arc length. Each sample stores three source indices and two blend factors. With evaluated positions `A`, `B` and `C` transformed into the hair object's space, reconstruct a point as follows.

```text
A = vertices[edge_a]
B = vertices[edge_b]
C = vertices[face_c]
edge = A + edge_t * (B - A)
base = edge + face_t * (C - edge)
```

Surface Follow samples normals with the same weights. It smooths the normal field, builds a tangent `T` from neighboring positions within the same strand and forms `Bside = normalize(N × T)`. The endpoints use one-sided differences. The volume displacement is `lift * N + drift * Bside + ext * T`. Projection accounts for non-perpendicular normals and tangents and attenuates poorly conditioned frames.

### Bind volume and groom corrections

1. Compute lock offsets from the 3D paths. The first three main points have zero volume offset. Capture the actual node axes at bind time and project the displacement into that basis.
2. Predict the two position blur passes in NumPy, each with neighbor weight 0.42. Restore the exact root after both passes. Attenuate only failed strands, then verify Blender's evaluated geometry with up to two retries.
3. Comb the polished paths, shape the back, solve bind clearance and limit bends. Store the correction as `groom_delta` in the local basis `(T × Bside, Bside, T)`. The graph resolves this vector in the pre-blur frame and adds it **after** smoothing so the clearance correction survives.
4. Evaluate the graph, check root anchors and strand quality, and save a bind-pose snapshot. Read evaluated geometry for animation. Raw `position` alone cannot reproduce playback.

### Crown and braid frames

The crown uses three separated upper vertices as a moving frame. Let `X` follow the first-to-second support, `Z` follow the normalized cross product of the two support edges and `Y = Z × X`. A point with `crown_coord = (x, y, z)` reconstructs as `A + xX + yY + zZ`. Bridges share the same frame. Independent motion of the three supports can rotate the entire crown.

**Skull Rigid** stores braid geometry in this frame too. **Deformable Cards** binds one spine per guide to source triangles. The three plies of a path share the spine samples, identified by `braid_path`. Each fibre stores its offset from the spine in `lift`, `drift` and `ext`. Reconstruction must agree with the intended weave within 0.5 mm at bind time. Both braid paths bypass the main position blur to preserve crossings.

### Live collision

The optional pure Geometry Nodes pass acts on main strands after grooming. Clothing runs first along a per-strand outward direction, then the face pass uses head-forward rays. Each pass casts **outside-in** at control points and segment midpoints. It combines adjacent deficits, accounts for strand radius and clearance, limits displacement and masks the applicable height or face region.

A Repeat Zone diffuses the required push with a one-sided maximum envelope. Starting with `u = raw`, each iteration sets `u = max(raw, blur(u))`. The blur uses two passes with weight 0.85. Clothing uses **12 iterations** and face clearance uses **8**. A final polish softens transitions, root masks protect attachments and temporary fields are removed. The viewport switch can bypass this work while leaving render evaluation enabled. Crown and braid geometry bypass live displacement.

## Curve attribute schema

`POINT` means one value per control point and `CURVE` one per strand. Geometry uses meters at the expected scene scale. Attribute names are case-sensitive. Check for optional layers before reading. IDs are local to a generated object and can change when inputs or budgets change.

| Attribute | Domain | Blender type | Meaning and presence |
| --- | --- | --- | --- |
| `position` | POINT | `FLOAT_VECTOR` | Local control point coordinates. Live source data holds the bind snapshot. |
| `radius` | POINT | `FLOAT` | Tapered render radius in meters. |
| `curve_type` | CURVE | `INT8` | Built-in curve type, set to Poly (0) when present. |
| `curve_id` | CURVE | `INT` | Zero-based deterministic strand index within the output. |
| `card_id` | CURVE | `INT` | Source island ID. Generated crown and braid fibres use −1. |
| `is_flyaway` | CURVE | `BOOLEAN` | Flyaway or wisp membership. |
| `hair_uv` | POINT | `FLOAT2` | Source texture UV when available. Crown entries use (−1, −1). |
| `hair_color` | POINT | `FLOAT_COLOR` | Original scene-linear RGBA used for shading and recalibration when colors were sampled. |
| `edge_a`, `edge_b`, `face_c` | POINT | `INT` | Evaluated vertex indices for the surface triangle or the three rigid supports. |
| `edge_t`, `face_t` | POINT | `FLOAT` | A-to-B blend followed by edge-to-C blend. Zero on rigid supports. |
| `lift`, `drift`, `ext` | POINT | `FLOAT` | Normal, lateral and tangent offsets in meters. Also encode surface-bound braid offsets. |
| `braid_path` | CURVE | `INT` | Guide path index on deformable braid fibres. All three plies share a path. |
| `groom_delta` | POINT | `FLOAT_VECTOR` | Optional local main-hair correction for guides, silhouette and clearance, applied after blur. |
| `hair_albedo` | POINT | `FLOAT_COLOR` | Calibrated linear RGBA written by material updates when adjustments apply. `hair_color` stays intact. |
| `bundle_id` | CURVE | `INT` | Secondary lock or braid ply ID. Crown uses −1. |
| `fringe_layer` | CURVE | `INT` | −1 outside fringe, 0 base, 1 ridge, 2 wisp. |
| `fuzz` | POINT | `FLOAT` | Soft shading weight for fine strands and flyaways. |
| `hair_tone` | POINT | `FLOAT` | Per-point tonal multiplier on fallback-colored hair. Also stored on braid fibres. |
| `hair_region` | CURVE | `INT` | 0 back/tail, 1 bangs, 2 side locks, 3 accent reserve, 4 crown, 5 separate braid. |
| `tail_group` | CURVE | `INT` | Optional 0/1 gathered-tail mask. Both sides of a twin tail can carry 1. |
| `crown_bridge` | CURVE | `INT` | Optional 0/1 transition-strand mask on a groom with crown. |
| `is_crown` | CURVE | `BOOLEAN` | Selects the three-anchor branch for crown strands and rigid braid fibres. Use `hair_region` to distinguish them. |
| `crown_coord` | POINT | `FLOAT_VECTOR` | Local coordinates in the three-anchor frame on crown or rigid braid geometry. |

### Object custom properties

Read these from the **object**, for example `obj.get("c2s_main")`. Feature-specific keys can be absent. The main counts exclude the separate child unless explicitly indicated.

| Key | Contract |
| --- | --- |
| `c2s_generated` | Marks generated data for guarded replacement and cleanup. |
| `c2s_socket`, `c2s_live_col_socket` | Modifier input identifiers for the driving cards and optional live collision switch. |
| `c2s_topology` | Evaluated vertex count, polygon count and SHA-256 digest of ordered loop vertex indices. |
| `c2s_steps` | Points per strand for this object. A braid can use a different count from its parent. |
| `c2s_main`, `c2s_crown`, `c2s_braid` | Traced main count, additional crown count and number of braid fibres on the child. |
| `c2s_region_counts` | Five counts ordered back, bangs, sides, accent, crown. Their sum equals `c2s_main + c2s_crown`. |
| `c2s_radius_mm`, `c2s_filtered_cards` | Head radius used in millimeters and number of islands excluded by the head layout. |
| `c2s_bridge`, `c2s_tail` | Counts of transition and gathered strands when the corresponding layer exists. |
| `c2s_guided`, `c2s_avoided` | Counts changed by guiding/shaping and by bind avoidance respectively, using a displacement threshold of 0.01 mm. |
| `c2s_plait` | Number of braid paths on the child. |
| `c2s_braid_bind`, `c2s_braid_max_root_offset` | For deformable braids, `SURFACE` and the maximum bind root offset from the spine in meters. |

## Constraints and failure modes

- Keep evaluated topology and index order stable across poses. Armatures, shape keys and topology-preserving caches are suitable. Regenerate after editing source topology, changing subdivision or resampling output curves.
- Match viewport and render modifier visibility and subdivision levels. Audits evaluate the viewport. Alembic uses render evaluation. A topology fingerprint cannot establish that every modifier produces equivalent geometry in both contexts.
- Binding audits reconstruct roots independently. A main or rigid root error above 0.005 mm, a deformable spine tracking error above 2 mm, a segment below 0.01 mm or a bend beyond 90° fails the audit. These limits differ from the [observed benchmark errors](VERIFICATION.md).
- Collision uses local sampling and bounded corrections. It provides neither cloth dynamics nor hair self-collision. Inspect fast motion, thin surfaces, deep contact and independently moving crown supports.
- Alembic carries evaluated geometry. Verification checks counts, presence of radius and sampled local coordinates. Keep the Blender file for live graphs, shaders and custom attributes.
