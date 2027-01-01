# Verification and benchmarks · v2.7.0

English | [简体中文](VERIFICATION.zh-CN.md)

The release evaluation covers **116 NumPy unit & property-based tests** (CI gates: `≥88%` total and `≥85%` per-module core coverage; measured: `93.6%` total, lowest module `87.3%`), **8 headless Blender integration suites** (measured: `82.5%` Blender-side executed-line coverage via `--blender-coverage`), **8 procedural hairstyle families**, and **5 external character benchmarks across 4 pipelines**. Automated CI runs a 3-version `strategy.matrix` across **Blender 4.2.23 LTS**, **4.5.18 LTS**, and **5.3.1** on Linux; Windows Cycles OptiX renders used Blender 5.3.1. These results describe the tested builds and scenes.

**All public CI tests use self-contained procedural meshes.** Copyrighted third-party character assets are external, are not distributed in this repository and are never required to run CI. The character results below are release observations. The procedural suite is the reproducible way to exercise the corresponding behaviors.

## Reproduce the public checks

From the repository root, use a standalone Python environment with NumPy. Substitute your Blender executable for the placeholder on the second line.

```sh
python -B scripts/ci_verify.py --core-only --strict-qa
python -B scripts/ci_verify.py --blender /path/to/blender --strict-qa --blender-coverage
```

The first command checks version alignment (`blender_manifest.toml` and `pyproject.toml`), Python syntax, `ruff` linting, full-package `mypy` typing, all 116 core tests with aggregate and per-module coverage gates, and deterministic package layouts/checksums. The full run adds Blender's `extension validate`, official `extension build`, an isolated extension installation, an operator and Alembic smoke test, a clean-profile reload, and the discovered `test_blender_*.py` suites. The smoke test compares the evaluated float32 position buffers on frames 1, 2 and 3 before and after reopening without the add-on.

To isolate a regression, run a single file with the commands in [Contributing](../CONTRIBUTING.md#run-the-checks). The Blender tests run in background processes with `--factory-startup --disable-autoexec --python-exit-code 1`. Disabling automatic execution still permits the explicitly invoked test driver. The reload checks also remove or omit the add-on to test native playback.

### Blender integration coverage

| Suite | Behavior checked |
| --- | --- |
| [Integration](../tests/test_blender_integration.py) | Classic double-shell selection, 18,000 × 16 native curves, attributes, material rebuild and static/animated Alembic. |
| [Live](../tests/test_blender_live.py) | Density presets, safe replacement, shape keys, transforms, topology rejection, subframes, fringe, export and reload. |
| [Guides](../tests/test_blender_guides.py) | Editable guides, changed tip direction, open clothing panel clearance, crossing counts and material recalibration. |
| [Crown](../tests/test_blender_crown.py) | 1,000 main plus 200 crown curves, support motion, export and regeneration without crown. |
| [Braid](../tests/test_blender_braid.py) | Two plaits, six ply IDs, separate material, combined audit, export and child cleanup. |
| [v2.5 regressions](../tests/test_blender_v25.py) | Material slots, texture override, mirrored cards, radius clearance, sparse queries, window direction and reload. |
| [Animation](../tests/test_blender_animation.py) | Deformable weave, shoulder drape, live and render-only collision, range audits, native reload and animated cache verification. |
| [Archetypes](../tests/test_blender_archetypes.py) | Procedural grooms, blur prediction, failed-strand retries, two braid bindings, pigment, scaling, mirroring, preview time and reload. |

## Performance

The **16-process cold-start comparison** measured the same two benchmark cases with v2.6.0 and v2.7.0. Each row compares one operation on one case. Speedup is the earlier duration divided by the later duration. A and B preserve the recorded order of the timing pairs.

| Operation | Case | v2.6.0 | v2.7.0 | Speedup |
| --- | :---: | ---: | ---: | ---: |
| Analyze Hair Cards | A | 0.200 s | 0.097 s | 2.06× |
| Analyze Hair Cards | B | 0.117 s | 0.069 s | 1.70× |
| Final 50k × 28 | A | 10.152 s | 8.840 s | 1.15× |
| Final 50k × 28 | B | 10.355 s | 9.755 s | 1.06× |

The lightweight **5,000 × 28** procedural preview took **0.34–0.39 s**. The Blender archetype test times the generation operator on a prepared curtain mesh and checks for a result under one second. This separate measurement excludes launching Blender and building the source fixture. Mesh complexity, collider selection, hardware and enabled layers affect timings.

v2.7.0 batches extraction, classification and collision screening. During binding, NumPy predicts the two Geometry Nodes position blur passes and reduces offsets only on suspect strands. On the isolated curl fixture the maximum absolute coordinate difference between the prediction and the evaluated GN output was **7.45e-08 m**, against a test limit of `1e-5 m`. The final audit still reads Blender's evaluated geometry.

## External cross-pipeline evaluation

The five non-bundled benchmarks exercise different failure modes. The descriptions identify geometry and input conventions only. Dynamic checks used **F1, F10 and F20** head poses. The comparison also covered native playback with the add-on disabled and automatic script execution off.

| External benchmark | Behavior under stress | What to inspect at F1 / F10 / F20 |
| --- | --- | --- |
| PMX dual-material segmented waist-length braid character | A long rear chain descends across separate low islands and two diffuse slots. | Follow the lower tiers through the pose change. Check tip reach, attachment and color continuity across slots. |
| Half-up layered curly anime character | Low exterior locks form a loose curtain below a tied section. | Check that the curtain survives filtering, curls retain their turns and the tied section gathers independently. |
| VRoid Studio short-hair `.vrm` avatar without bangs | A swept-back hairline can put the inferred center behind the face bounds. | Check head orientation, the exposed forehead, short locks and ear clearance. |
| High-ponytail accent anime character | A compact tie, projecting tail and rare pigment share the main budget. | Check tie tracking, loose outer volume, accent retention and clearance near the ears. |
| Long-straight headband-braid PMX character | A transverse crown arch competes with loose side locks and a curved skull. | Check band precedence, weave crossings, crown clearance and the straight rear silhouette. |

### Five general fixes

These checks use shape, proximity and head-relative coordinates throughout. No character identifiers are needed.

1. **Connected hanging segments.** Search downward from rear locks, then back from sufficiently deep attached tips. Retain the connected tiers while rejecting shallow fragments and isolated deep pieces. The scalp cannot bridge unrelated chains.
2. **Low exterior layers.** Admit long outward-facing rear locks into the normal back budget and relax the tracing floor for those cards. Interior and inward-facing controls stay excluded.
3. **Braid classification and crossings.** Prefer a spanning arch. Require paired side strips to hang down, reject horizontal temple wraps and ease sharp automatic crossovers while preserving endpoints.
4. **Head estimation without bangs.** Constrain depth and height using face bounds only when the estimated depth falls outside the face. Preserve an in-bounds estimate and honor an explicit head reference.
5. **Residual ear and skull clearance.** Recheck whole segments for thin face contacts and distribute corrections without moving the bound main roots. When translating an entire crown strand fails, apply a smoothed local radial lift around curved skull surfaces.

The associated public regressions are in [core archetypes](../tests/test_core_archetypes.py) and [clearance and drape tests](../tests/test_core_v26_drape.py).

### Recorded measurements

| Comparison | Observed result | Interpretation |
| --- | ---: | --- |
| Dynamic head poses, F1 / F10 / F20 | **≤ 0.0002 mm** | Reported upper bound for root error across the tested poses. |
| Unchanged baseline geometry | **0.000000 mm** | Bit-identical baseline in the parity comparison. |
| Cycles OptiX, 10 views | **0.085 / 255** | Mean absolute RGB difference on the 0–255 channel scale. |
| Animated Alembic round trip | **0.0 m** | Reported maximum sampled local coordinate error. Curve and point counts matched and `radius` was present. |

The pose result is a shared upper bound. Individual character-by-frame readings and a mapping from the two timing cases to character names are unavailable in the public test records. The baseline result measures unchanged geometry, while the render comparison measures pixels. Neither establishes zero intersection counts.

### Compare a new character

1. Bind at the rest pose with a fixed seed. Record the Blender version, device, card count, main and crown counts, braid count, points per strand and collider setup.
2. Pose the head at F1, F10 and F20. Enable **Collision in Viewport** if live collision is part of the comparison. Leave **Audit Frame Range** off to record each pose separately. A range audit summarizes the worst frame and cannot recover the three individual readings.
3. At each pose, save **Check Live Binding** results for root or spine error, folds and shortest segment. Run **Check Intersections** and record the per-mesh columns separately. The second main-hair column is a subset of the first.
4. Reopen a saved copy without the add-on and with auto-execution disabled. Compare evaluated positions at the same frames. For a render comparison, hold camera, lighting, sampling seed, color management and resolution fixed.
5. Export frames 1–20 with **Verify Round-Trip**. The first, integer midpoint and last samples are F1, F10 and F20. Export the braid separately if present.

## Procedural archetype matrix

[`test_core_archetypes.py`](../tests/test_core_archetypes.py) constructs triangulated UV grids in a Z-up head frame with a nominal 0.105 m radius. [`test_blender_archetypes.py`](../tests/test_blender_archetypes.py) builds native objects from selected fixtures. The eight rows group related tests. Some cases have dedicated numerical assertions and share a Blender fixture with another case.

| Family | Core assertions | Blender coverage |
| --- | --- | --- |
| 1. Long straight full head | 1,200 paths span back, front and sides. No false tail. The measured rear gap drops below half its initial size, roots stay fixed and crown coordinates reconstruct within `1e-8` absolute tolerance. | Curtain fixture drives scaling, forced retry and 5k preview checks. Preview has 5,000 main and 1,050 crown curves. |
| 2. High ponytail | 640 paths. One group covers the rear paths. Gathering narrows the inner spread, retains more than 80% of the outer spread and preserves returning tips and roots. | Dedicated tie and spread assertions run in the core suite. |
| 3. Twin and low ponytails | Symmetric and asymmetric twins stay on their own sides. Two small ties each retain 20 of 200 paths. A low tie at −0.50 head radii is detected while a loose curtain is rejected. | The gathered mask matches `c2s_tail` and selected roots extend beyond ±0.8 head radii on opposite sides. |
| 4. Short spikes and upward ahoge | All 12 spikes and the upward tuft survive. The tuft starts at 1.32 radii and points outward. Separate controls protect ordinary bangs and rear ties from reversal. | Every source lock contributes roots, crown count is positive, filtered count is zero and the tuft rises from its lower end. |
| 5. Helical ringlets | 96 paths × 48 points for each of 270°, 300° and 315°. Unwrapped angles increase, preserve the turn and show no folds. | Isolated 270° curls retain a median sweep above 1.35π. The test compares NumPy blur against GN and counts evaluated reads. |
| 6. Headband and paired braids | A spanning arch takes priority. Two 61-point side paths bind shared spines within `1e-6 m`. Six plies have 30 fibres each. Temple wraps are rejected. | Both rigid and surface binding produce two 90-fibre plaits. Each side samples its own slot. Both pass the fold audit. |
| 7. Black hair with a red accent | Reserved strands originate on the red card. Calibrated dark mean is ≤ 0.035 and red exceeds both other channels by more than 0.6. | Dark mean ≤ 0.04. Mean red channel on the accent exceeds 0.5 and the other channels stay below 0.1. |
| 8. Extreme scale and mirror | At 0.1× and 10×, normalized radius, traced positions, offsets, shaped hair and crown match 1× within `1e-5` absolute tolerance. | 0.1×, 10× and mirrored X retain a crown. Estimated radius differs from expected by less than 5%. |

The archetype reload check reopened **13 outputs** with the add-on unregistered and scripts disabled. It compared evaluated positions with an absolute tolerance of `1e-6 m` and checked for zero folds. A separate retry test injects two bad offsets and verifies that unaffected strands retain their offsets.

## Animation and export controls

The public [animation fixture](../tests/test_blender_animation.py) uses **F1–F5**, a separate sequence from the external character poses. At F5 the moving shoulder test reduced crossings from **320 to 0** with **0.0000 mm** reported root drift. The bind-pose drape comparison measured **9.514 mm** of lift and **6.672 mm** less forward flare. A deforming braid tip moved **−44.941 mm** along Y while preserving alternating crossings.

Native reload matched on all five frames. Live and render-only collision exports each reimported **320 curves and 11,520 points** with radius present and **0.0 m** reported maximum coordinate error at F1, F3 and F5. The exporter compares the first, integer midpoint and last frame with a `1e-5 m` limit. It checks for the radius attribute, without comparing every radius value.

A sampled audit cannot rule out contact between frames, radius-only grazing or strands wholly inside a surface. For a production shot, inspect the extreme poses, match viewport and render modifiers and verify each exported object separately. See the [artist workflow](USER_GUIDE.md) and [binding contract](ARCHITECTURE.md).
