# Changelog

English | [简体中文](CHANGELOG.zh-CN.md)

All notable changes to Card2Strand Hair Generator are recorded here.
This history follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and uses [Semantic Versioning](https://semver.org/).

For older projects, work backwards through the compatibility notes before
regenerating. These settings reproduce earlier processing choices. For an exact
historical build, use the corresponding version and keep a copy of the original
`.blend`. See the [User Guide](docs/USER_GUIDE.md) for the current workflow.

| Version | Main changes |
| --- | --- |
| [2.7.0](#270) | Faster binding, eight hairstyle archetypes, cross-pipeline fixes and release automation |
| [2.6.0](#260) | Shoulder drape, live collision, deformable braids and frame-range audits |
| [2.5.0](#250) | Local color matching, radius-aware clearance, scale and mirror support |
| [2.4.0](#240) | Crown edges, temple hairlines, ponytail volume, tip curl and braid variation |
| [2.3.0](#230) | Crown bridges, ponytail gathering, rear gap filling and separate braids |
| [2.2.0](#220) | Editable guides, bind-pose avoidance, intersection checks and color calibration |
| [2.1.0](#210) | Card filtering, regional density and crown generation |
| [2.0.0](#200) | Live Geometry Nodes binding, silk shading and animated cache verification |
| [1.0.0](#100) | Classic static generation, scalp snapping and Alembic export |

## [2.7.0]

### Added

- Added an eight-archetype regression set covering long straight hair, high
  ponytails, twin and low ponytails, short spikes and upward ahoge, spiral curls,
  braids, black hair with red accents, and extreme scale. Blender tests also
  check negative scale, reload without the add-on and a 5,000 × 28 preview.
- Added a local CI runner and GitHub Actions workflows for core tests, official
  Blender Extension validation, an isolated install smoke test and all eight
  Blender suites. CI uploads Extension and legacy ZIPs with `SHA256SUMS.txt`.
  Tags matching `vX.Y.Z` trigger verification and GitHub Release publication.
- Added [English](README.md) and [Simplified Chinese](README.zh-CN.md) front pages,
  a [User Guide](docs/USER_GUIDE.md), [Architecture & Curve Data](docs/ARCHITECTURE.md),
  [Verification & Benchmarks](docs/VERIFICATION.md), a [roadmap](docs/ROADMAP.md),
  [contribution guidelines](CONTRIBUTING.md) and a [security policy](SECURITY.md).

### Changed

- Vectorized mesh extraction, card classification and collision candidate screening
  with NumPy. Binding simulates both Geometry Nodes smoothing passes before
  reevaluating the dependency graph. Only strands that fail screening have their
  offsets reduced. Blender's evaluated curves still supply the final root and fold checks.
- Measured ~0.34–0.39 s for a synthetic 5,000 × 28 preview and ~7–9 s for
  50,000 × 28 on production rigs. Two separate cold-start cases took **8.840 s**
  and **9.755 s** at 50,000 × 28. Validation spans four pipelines and five real
  characters, with 116 core tests (including property-based oracles, packaging,
  i18n, and per-module coverage checks) and eight Blender integration suites
  verified across Blender 4.2.23 LTS, 4.5.18 LTS, and 5.3.1. Reported root
  error was ≤ 0.0002 mm and sampled animated Alembic point error was 0.0 m.
- Gather twin ponytails independently and recognize low ties at the nape.
  Short cuts use length thresholds derived from the cards so spikes and rising
  ahoge survive filtering. Tight helical locks retain their original turns.
- Automatic braiding prefers a continuous arch spanning the crown. When no arch
  qualifies, symmetric narrow hanging cards can produce two side braids. Each
  braid samples its own card color. Side braids leave the temple hairline alone.

### Fixed

- Restored segmented, waist-length hanging braids that crossed the low-island
  cutoff. A 3D proximity search follows connected cards down from rear locks,
  then traces back from deep tips. Shallow fragments and disconnected pieces
  stay excluded, and the scalp cannot join unrelated chains across the neck.
- Preserved long, outward-facing lower-back locks on half-up styles. They share
  the normal back density budget and can start below the usual root cutoff,
  keeping the lower curtain separate from the tied section.
- Rejected horizontal temple wraps that looked like matching side braids.
  Paired candidates must actually hang down. Sharp automatic weave crossovers
  are eased without moving the path endpoints.
- Corrected head-center estimates on swept-back styles without bangs. When the
  estimated depth falls outside the supplied face mesh, its bounds constrain
  depth and height. An explicit **Head Center Ref** still takes precedence.
- Added a residual 3D clearance pass for ears and thin face surfaces. It checks
  whole segments as well as knots and midpoints, spreads corrections along the
  affected lock and retries unresolved strands while preserving the bound root.
- Fixed crown penetration on curved or elongated skulls. If translating the
  entire strand would bury the opposite temple, the solver lifts individual
  knots radially, measures remaining penetration and smooths the local lift.

## [2.6.0]

### Added

- **Shoulder Drape** defaults to **0.75**. Assign **Body / Clothing** to blend
  bind-pose clearance with the 3D surface normals. Hair follows the shoulder
  contour with less forward flare. Set the strength to **0** for the previous
  bind-pose avoidance.
- **Live GN Collision** defaults on when a head or clothing collider is assigned.
  After bind-pose clearance, native Geometry Nodes adjust main hair on each
  frame with the roots locked. Crown and separate braid strands are excluded
  from this live pass. Use a **Head Center Ref** that follows the head.
- Disable **Collision in Viewport** to reserve live collision for rendering and
  Alembic export. Saved bindings continue playing with the add-on disabled or
  with automatic Python execution blocked.
- **Braid Binding** defaults to **Skull Rigid** for headbands. Choose
  **Deformable Cards** for hanging braids. Lay an open guide along continuous
  cards so all three plies share a bending spine and the same surface anchors.
  Move the guide closer if it crosses gaps or strays too far from the cards.
  The curve-domain `braid_path` identifies each shared guide.
- **Audit Frame Range** samples the scene range evenly for **Check Live Binding**
  and **Check Intersections**. **Audit Frames** defaults to **5** and accepts
  **2–64**. Both operations restore the original frame and subframe.
- Binding audits report the frame with the largest error and the shortest
  segment across all samples. Intersection audits select the frame with the
  most intersecting strands separately for each mesh. The post-root count
  breaks ties. Audits use viewport evaluation, so check intervening poses
  and any render-only collision separately.

### Changed

- Configure the new controls in **Next Gen** at the rest frame and run
  **Generate & Bind**. To retain the earlier behavior, set **Shoulder Drape**
  to **0**, disable **Live GN Collision**, keep **Skull Rigid** and leave
  **Audit Frame Range** off for current-frame checks.
- Limited garment sampling to occupied cells and the intervals needed for
  sideways detours, reducing work on sparse meshes.

### Fixed

- Stabilized the upper support frame when the crown anchors come from a single
  island. Surface-bound braids now check spine reconstruction at bind time.

## [2.5.0]

### Added

- **Match Crown Color** defaults to **0.85**. Crown strands sample nearby main
  roots, automatic braids prefer their band texture and hand-drawn braids
  sample main hair near the guide. Set it to **0** for one global median color.
- **Parting Depth** defaults to **0.65**. It deepens the part and holds the
  front transition strands close to the main locks. **Taper Braid Ends**
  defaults to **0.75** and staggers the fiber ends while tucking them inward.
- **Window Light Ref** takes the local +Z direction of a Sun, Area or Spot
  light. For other objects it uses the direction from the head center to the
  reference. Clear the reference and run **Build / Update Hair Material** to
  restore the default highlight. Window-only edits need just a material update.

### Changed

- Next Gen reads the diffuse texture of each card's material slot. Leave
  **Texture Image** blank for automatic sampling. A manually selected image
  overrides every slot. Regenerate at the rest frame to resample the source.
- With colliders assigned, bind-time clearance rechecks crown and braid
  centerlines, control points and segment midpoints. Small translations aim for
  the strand radius plus **0.15 mm** of clearance. Inspect deep penetrations
  and large movements by hand.
- Full-head lock volume and fringe layering scale with head radius. Tip curl
  follows the existing bend more closely. Regenerate at rest after geometry,
  color sampling, parting or taper changes.

### Fixed

- Corrected triangle winding on mirrored cards with negative scale.
- Protected dark and saturated pigments during calibration and improved
  clustering on narrow UV strips.

## [2.4.0]

### Added

- Added five dimensionless **0–1** strengths to **Next Gen → Crown & Long Hair**.
  They use local card shape and head radius. Tune at preview density, regenerate
  at rest and check again at final density. Inspect high bangs, close-fitting
  accessories and extreme poses from above and from the side.
- **Feather Crown Edge** defaults to **0.95**. The angle and height of leading
  main-hair segments define the upper edge of the bangs. The crown lifts locally,
  roots stagger and transition strands turn gradually. A curvature limit suppresses
  short hooks. Reduce it if the crown covers raised bangs. **Blend Crown Roots**
  still controls how many transition strands are used.
- **Temple Hairline** defaults to **0.90**. A spanning band defines a sloped
  hairline. An ordinary crown leaves a notch around the ear. The fit needs no
  named ear bones or masks and survives disabling the braid. Reduce the value
  if too much of an accessory edge shows.
- **Ponytail Fullness** defaults to **0.62**. It restores volume in each plane
  perpendicular to the tail below a detected tie. **Ponytail Gathering**
  controls inward fill, while fullness controls the spread of the outer curls.
- **Follow Tip Curl** defaults to **0.28**. The final bending plane determines
  curl direction. Straight tips and strong existing curls retain their shape.
  Higher values increase both tip curvature and length variation.
- **Braid Variation** defaults to **0.80**. All three plies share a slowly
  varying pitch with the same total turn count. The seed controls local thickness,
  roll and edge wisps. Reuse it to reproduce the pattern or change it for a new one.

### Changed

- To recover 2.3 finishing, set all five strengths above to **0** and regenerate.
- The project adopted [GPL-3.0-or-later](LICENSE).

## [2.3.0]

### Added

- **Next Gen → Crown & Long Hair** uses geometry in the head reference frame
  (+Z up, −Y forward) and the estimated or manually specified head radius.
  Return to the rest frame and run **Generate & Bind** after changes.
- **Blend Crown Roots** traces backwards from upper main-hair tangents to fit
  arcs over the skull. Bridge strands taper along the start of the original
  lock and blend sampled root color into crown color. They use part of the
  existing crown budget and require a full head with the crown enabled.
  When accessories intersect the fill, the solver first tries small moves
  along the collider normal.
- **Ponytail Gathering** locates ties from dense root clusters and long paths
  reaching away from the head. Each group gets its own axis. Inner layers
  converge more strongly, leaving loose outer curls. High values narrow the
  silhouette. Rear hair without a detected tie stays ungathered.
- **Close Rear Gaps** measures lateral density at successive heights and steers
  nearby loose strands into sparse areas. The offsets vary smoothly with height.
  Roots, strand count and original triangle bindings stay fixed. Lower the
  strength to preserve intentionally separated locks.
- **Separate Braid → Detect Crown Band** originally looked for a narrow arch
  spanning the temples over the crown and skipped braiding if none was found.
  Turn it off if a rigid accessory is mistaken for a band. Version 2.7 also
  recognizes paired side strips.
- **Curve Object** accepts open Poly or Bézier paths. Each spline supplies the
  centerline for one three-ply braid, with **2,700 fibers per braid** by default.
  Width and pitch are fractions of head radius. The generator widens short
  pitches to prevent tangles and caps the weave at **16 full turns**.
  **Band Offset** affects automatic paths only. Regenerate after editing a path.
- Braids are a separate native `CURVES` child with the suffix `• Braid`, their
  own material and independent visibility. Updating the parent material also
  updates the braid. **Check Intersections** adds a fourth count for braid hits.

### Changed

- Crown strands, bridges and rigid braids follow three upper support points.
  From 2.6 onward, hanging braids can follow deforming cards instead.
- Select the main hair and braid separately and export each to its own Alembic
  file. Replacing the parent also replaces its generated braid. Duplicate the
  braid and clear its parent before making edits you want to keep.
- To reproduce 2.2 behavior, first restore 2.3 finishing, set **Separate Braid**
  to **Off**, then set **Blend Crown Roots**, **Ponytail Gathering** and
  **Close Rear Gaps** to **0**.

## [2.2.0]

### Added

- **Next Gen → Guides & Bind Clearance** works in Object Mode at the rest pose.
  The head reference uses local +Z up and −Y forward. Cards, colliders and
  guides can each have their own object transforms.
- **Guides → From Locks** follows each bundle's mean path by default. After
  blending directions, the solver restores segment lengths in order and pins
  the roots. **Influence** matches roots and initial segments within a radius.
  **Guide Strength** controls the turn. Unmatched locks retain their flow.
- For manual combing, generate once and click **Create Editable Guides**.
  It extracts up to **48** representative open polylines, selects the curve
  object and switches to manual guides. Move points in Edit Mode, return to
  Object Mode and regenerate. A custom **Curve Object** can contain multiple
  open Poly or Bézier splines running from root to tip.
- **Head Collider** accepts an optional face mesh. It rejects traced paths
  whose root segments cross the face. On a full head it also filters short
  cards buried inside the skull.
- **Body / Clothing** accepts an optional collection of body, collar and garment
  meshes. Exclude the source cards. The solver samples the outermost surfaces
  from the front and back in head space, so open meshes work. **Upper Z / Head
  Radius** defaults to **−0.56** to keep headwear out of collar avoidance.
- Protruding obstacles trigger lateral detours. The solver limits stretching
  and rechecks clearance inside segments. **Collider Clearance** targets
  **2.5 mm**. Root locks, fold prevention and displacement limits take priority.
  Crown and braid radius checks are covered under 2.5.
- **Check Intersections** reports three counts per evaluated mesh at the current
  frame, in order — all intersecting main strands, main strands still intersecting
  after skipping the first three segments, and intersecting crown strands.
  Each strand counts once per mesh and can hit several meshes. Separate braids
  add a fourth column from 2.3 onward.
- The audit tests centerline polylines and ignores hits within **0.0001 mm**
  of a segment endpoint. Occluded contacts and accessory attachments can count.
  Radius-only grazes and strands entirely inside a surface can escape detection.
- **Color & Material** adds **Auto Color**, **Color Exposure (EV)** and
  **Color Saturation**. Calibration estimates the dominant linear color,
  identifies accents, reduces lighting differences between similarly colored
  texture regions and adjusts roots, reflections and self-shadowing.
  Exposure affects hair color only. Unsampled strands use the fallback color.

### Changed

- **Build / Update Hair Material** recalibrates from the original samples
  every time. The point attribute `hair_albedo` holds calibrated linear color
  while `hair_color` keeps the source. Regenerate after changing the texture or UVs.
- Guides and bind clearance are stored in surface-local coordinates as the
  point vector `groom_delta`, applied after smoothing. They follow the cards
  during playback. Rebind at rest after editing guides or changing colliders.
- Match viewport and render modifier levels on the head and clothing. Inspect
  bands, layered surfaces, the backs of shoulders, tight bends and large poses.
  The live pass introduced in 2.6 uses ray samples, can miss thin edges or rapid
  motion, and provides neither self-collision nor volume preservation.
- To reproduce 2.1 behavior, set **Guides** to **Off**, clear **Head Collider**
  and **Body / Clothing**, set **Auto Color** and **Color Exposure (EV)** to
  **0**, and set **Color Saturation** to **1**.

## [2.1.0]

### Added

- Select the source in **Next Gen** and run **Analyze Hair Cards**. For full
  hairstyles, use an Empty at the skull center as **Head Center Ref**. The
  generator reads its translation and rotation (+Z up, −Y forward). Without
  one it estimates position from upper cards and uses world axes. For unusual
  proportions, set **Head Radius** manually in **Density & Crown**. Zero means auto.
- **Smart Card Filter** activates with enough coverage above and around the head.
  Head-relative tests flag low islands, fragments and inward faces, then
  distinguish broad skull caps from nape underlayers. Long outward-facing
  underlayers starting at the nape can use up to **24% of the back budget**
  to fill gaps. Sparse or partial inputs retain local card processing.
- If low locks or cards with reversed normals disappear, lower **Minimum Top /
  Radius** or disable **Smart Card Filter**. **Deduplicate Inner Shells**
  and **Skip Crown Cap Dome** remain independent controls.
- **Regional Density** starts with weights of **63 / 22 / 14 / 1** for back and
  tail, bangs, side locks and accent reserve. Changing a weight redistributes
  the remaining strands proportionally among available regions. The main total
  stays fixed. Missing regions and regions without traceable open paths return
  their share. At least one weight must be positive. Disable the option for
  area-based sampling.
- **Accent Reserve** uses rare colors in normalized texture RGB. Higher
  **Color Distance** values are more selective. Ordinary sampling can also hit
  accents, so this reserve counts only the dedicated allocation.
- **Generate Crown** fits an envelope to the upper mesh and combs tapered fill
  strands from an adjustable part toward the nape. **Extra Crown / Main**,
  **Parting Bias**, **Crown Loft** and **Suppress Top Wisps** control count,
  part position, outward lift and flyaway suppression. Both ends taper.
  A full head gets **21%** extra by default, or **10,500** crown strands for
  **50,000** main strands. Partial cards do not force crown generation.

### Changed

- Main and crown hair share one `CURVES` object. Main strands stay bound to
  triangles. The crown consists of curves following three widely spaced upper
  supports, best suited to a mostly rigid skull. Supports on independently
  moving locks can drift relative to one another. Check representative poses.
- Object properties expose main and crown totals, five regional counts, estimated
  radius and rejected island count. Alembic exports both evaluated layers.
  Use `hair_region` in Geometry Nodes to separate them.
- To recover 2.0 processing, restore 2.1 settings as described under 2.2, then
  disable **Smart Card Filter**, **Regional Density** and **Generate Crown**.
  Keep the same head center, UV map and random seed. Existing node graphs can
  play directly. Review new defaults before regenerating an older scene.

## [2.0.0]

### Added

- Introduced **Next Gen** as the default live pipeline alongside **Classic**.
  In Object Mode at rest, select a hair-only mesh or set **Hair Cards Mesh**
  explicitly. An empty field uses the active mesh. Work in meters with +Z up
  and −Y forward. An Empty at the skull center helps distinguish shells and
  front and back regions.
- **Across Strand → Auto per Island** chooses the transverse coordinate per
  UV island. If paths cross the card, try constant U or constant V. Toggle
  **Reverse Roots / Tips** for inverted flow. **Float Attribute** accepts a
  named per-vertex float that changes across the width and remains roughly
  constant along the flow. It works without UVs using the fallback color.
- Area-weighted triangle seeds trace connected isolines in both directions.
  Arc-length resampling within triangles stores three evaluated vertex indices
  and two interpolation weights per point. This supports sparse quads, UV seams
  and rotated atlases. Prepare closed loops, severely self-intersecting UVs and
  continuous caps without a stable transverse coordinate before tracing.
- **Analyze Hair Cards** reports islands, outer shells and rejected inner shells.
  Disable deduplication if single-sided cards pair incorrectly. Lower
  **Min Lock Length** or **Min Island Tris** if small locks disappear.
- Secondary locks group strands by their 3D paths, targeting **86 strands per
  lock**. Parallel-transport frames guide **Sweep**, elliptical **Spread**,
  tip clumping and stagger, flyaways and back undercoat. **Layer Front Bangs**
  selects tips relative to the head center using half-width, front distance
  and tip height range, then separates the base layer, ridges and wisps.
- **Hair • Surface Follow** takes the original mesh through **Hair Cards**.
  Measured Geometry Nodes normal, transverse and tangent axes project volume
  into `lift`, `drift` and `ext`. The first three points get zero volume offset
  and final smoothing skips the root. Generation checks evaluated strands and
  reduces offsets on failures. Playback and rendering need no Python frame handlers.
- **Check Live Binding** checks the topology fingerprint, root anchor error,
  shortest segment and folds over **90°**. Test a shape key or scrub the
  timeline. Armatures, shape keys and topology-preserving caches work while
  evaluated vertex indices remain stable. Match subdivision levels for viewport
  and render. Rebind at rest after replacing the mesh, reordering vertices or
  faces, or changing subdivision. **Hide Source Hair** keeps the mesh as driver.
- Added a Cycles silk material with linear point colors, Chiang hair shading,
  fine secondary reflection, backlit transmission and a camera-only Kajiya–Kay
  highlight. Set **Window Sheen** to **0** to disable it. Use **Build / Update
  Hair Material** for shader parameters. Regenerate for new sampled colors,
  thickness or lock geometry.
- Added Simplified Chinese controls and a self-contained demo with a packed
  texture. Nine shape-key cards drive 5,000 strands on frames **1–49**.
  Return to frame 1 to tune **Strands per Lock**, **Sweep** and **Spread**.
  **Preview 5k** and **Final 50k** set the count and 28 points per strand.
  Run **Generate & Bind** again to apply either preset.
- The demo scene `card2strand-demo.blend`, still `card2strand-preview.png` and
  48-frame `card2strand-motion.mp4` are separate from the install ZIPs.
  Run `scripts/build_demo.py` in a fresh background Blender process to build
  the scene and still. The script clears its scene. Press **F12** in the saved
  scene to render with Cycles.

### Changed

- **Replace Existing** accepts only same-name local curves marked as generated
  by Card2Strand 2.x. The old output is removed only after success. Choose a
  new **Output Name** to preserve hand edits or 1.x results.
- Keep the source `.blend` for further edits. **Alembic Export** takes an
  `.abc` destination and a scene or custom frame range. **Verify Round-Trip**
  reimports the cache and compares curve and point counts, the presence of
  the radius attribute and local point coordinates at the first, middle and
  last frames.

## [1.0.0]

### Added

- Released the static volumetric generator now available as **Classic**.
  The default is **18,000 strands × 16 points**. Blender's bundled NumPy,
  BVH and KD-tree utilities handle generation without external packages, a
  network connection, a separate solver or a character project.
- Split the mesh into UV islands and matched double shells through quantized
  3D seam vertices. Removing the inner shell avoids duplicate, inward-facing
  roots while retaining the sculpted lock thickness.
- Chose U or V per island for rotated textures. With absent or ignored UVs,
  scalp distance and principal-axis analysis orient guides. Height near the
  scalp helps disambiguate bangs lying against the forehead.
- Built a Bishop frame along each guide and scattered strands with a 2D Halton
  sequence in elliptical sections of varying width and thickness. Added
  tip clumping into one to three sub-locks, curl noise fading to zero at the
  root, flyaways, adjustable root radius and tip taper.
- **Snap Roots to Scalp** projects roots onto scalp triangles. **Max Snap Dist**
  defaults to **36 mm** to protect detached ponytail roots. Use **0** to snap
  all roots. A watertight head and neck collider can push strands clear at
  generation time. Static curves can pass through downstream modifiers before export.
- Sampled diffuse color before adding noise using barycentric UV interpolation
  on the nearest triangle. Stored linear `hair_color` and `hair_uv` per point
  and stable curve, source and flyaway identifiers per strand. The Chiang
  Principled Hair material combines quantized random variation, darkened roots,
  backlit transmission and softer flyaway shadows.
- Added Extension and legacy add-on packages, core unit tests, headless Blender
  integration checks, and static and animated Alembic export with optional reimport.

### Fixed

- Worked around skipped animation samples after frame 1 in Blender 5.3.
  **Blender 5.3 AnimTimeTag Fix** temporarily connects Scene Time to a
  zero-offset Set Position operation, then removes the modifier after export.

## Curve attributes across 2.x

Some attributes appear only when the corresponding layer is enabled. See [Architecture & Curve Data](docs/ARCHITECTURE.md)
for the evaluated geometry and node graph.

| Attribute | Domain | Meaning |
| --- | --- | --- |
| `position`, `radius` | POINT | Point position and radius. Raw live coordinates are a bind-frame snapshot. |
| `curve_id`, `card_id`, `is_flyaway` | CURVE | Stable strand ID, source island and flyaway flag. |
| `hair_uv`, `hair_color` | POINT | Source UV when available and sampled linear RGBA when present. |
| `edge_a`, `edge_b`, `face_c`, `edge_t`, `face_t` | POINT | Three evaluated mesh indices and two interpolation weights. |
| `lift`, `drift`, `ext` | POINT | Normal, transverse and tangential offsets. |
| `braid_path` | CURVE | Guide ID for the three plies sharing deformable braid anchors. |
| `groom_delta` | POINT | Local main-hair guide and clearance correction applied after smoothing. |
| `hair_albedo` | POINT | Calibrated linear color, preserving the original `hair_color`. |
| `bundle_id`, `fringe_layer` | CURVE | Secondary lock and fringe layer. Non-fringe strands use −1 for the layer. |
| `fuzz`, `hair_tone` | POINT | Soft-shadow weight for wisps and brightness multiplier for fallback color. |
| `hair_region` | CURVE | 0 back, 1 bangs, 2 side locks, 3 reserved accents, 4 crown, 5 separate braid. |
| `tail_group`, `crown_bridge` | CURVE | Gathered ponytail and crown transition markers when present. |
| `is_crown`, `crown_coord` | CURVE / POINT | Rigid frame flag and local coordinates for crown strands and rigid braids. Crown `card_id`, `bundle_id` and texture UVs use −1. |
