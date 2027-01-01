# Card2Strand Hair Generator

*Convert game and anime hair-card meshes into live, volumetric Blender `CURVES` with zero third-party dependencies and zero runtime Python handlers.*

English | [简体中文](README.zh-CN.md)

[![CI](https://github.com/springfieldpsk/card2strand-blender/actions/workflows/ci.yml/badge.svg)](https://github.com/springfieldpsk/card2strand-blender/actions/workflows/ci.yml)
[![Latest Release](https://img.shields.io/github/v/release/springfieldpsk/card2strand-blender)](https://github.com/springfieldpsk/card2strand-blender/releases/latest)
![Blender](https://img.shields.io/badge/Blender-4.2%2B%20%7C%205.3%20Verified-E87D0D)
[![License](https://img.shields.io/badge/License-GPL--3.0--or--later-blue.svg)](LICENSE)
![Dependencies](https://img.shields.io/badge/Dependencies-None%20(Stdlib%20%2B%20NumPy)-brightgreen)

**[Download v2.7.0](https://github.com/springfieldpsk/card2strand-blender/releases/tag/v2.7.0)**
· [User guide](docs/USER_GUIDE.md)
· [Benchmarks](docs/VERIFICATION.md)
· [What's new](CHANGELOG.md#270)

Keep the rig you already have. **Next Gen** traces the flow of each card,
builds volume around the traced paths and binds the strands to the original mesh.
Animate the cards as usual, then render the curves in Cycles or export an animated Alembic cache.

## Why Card2Strand?

- **Live native Geometry Nodes binding.** Strands follow armatures, shape keys
  and topology-preserving caches. Measured root error was **≤ 0.0002 mm** (sub-micron).
  Saved grooms play with the add-on disabled and `--disable-autoexec`.
- **Hair cards from different pipelines.** Geometry and UVs drive detection,
  with no character-specific rules. Supported inputs include double-sided solid cards,
  rotated UV atlases, multiple material slots and mirrored or scaled rigs.
  Tested styles include high, low and twin ponytails, layered half-up curtains,
  segmented waist-length braids, short spikes and ahoge, tight spiral curls,
  headband braids, twin side braids and styles without bangs.
- **Bind-pose draping and live collision.** Strands follow 3D shoulder normals.
  A second pass targets residual ear contacts and lifts crown points around the skull.
  Optional pure Geometry Nodes collision runs per frame on the main hair.
  Toggle it in the viewport and audit binding and intersections across frames.
- **Cycles silk shading and automatic pigment calibration.** A Chiang Principled
  Hair BSDF combines two specular lobes with a camera-only Kajiya–Kay window highlight.
  Per-material diffuse sampling preserves color variation, with safeguards for
  very dark and saturated pigments.
- **Vectorized generation and Alembic verification.** NumPy batches extraction,
  classification and collision screening. Generation took **~0.34–0.39 s** for a
  synthetic 5k preview and **~7–9 s** for 50k × 28 on production rigs.
  Automatic reimport measured **0.0 m** point error on the tested animated cache.
- **Classic static fallback.** The v1.x generator scatters strands through
  elliptical cross-sections and can snap roots to a scalp, even on cards without UVs.

## Quick start in 3 steps

1. **Install one package.** Download `card2strand-2.7.0-ext.zip` from
   [Releases](https://github.com/springfieldpsk/card2strand-blender/releases).
   In **Edit → Preferences → Get Extensions → Install from Disk**, select the ZIP
   and enable Card2Strand. For a legacy add-on install, use
   `card2strand-2.7.0-legacy.zip` under **Preferences → Add-ons**.
2. **Select the cards.** In Object Mode at the rest pose, select a mesh containing
   only hair cards. Use +Z up, −Y forward and 1 Blender unit per meter.
   Start with open strips and a UV map, or provide a float attribute as described below.
   Open **3D Viewport → N-Panel → Card2Strand** and keep **Next Gen** selected.
   For a full head, an Empty at the skull center makes a useful **Head Center Ref**.
3. **Generate a preview.** Click **Analyze Hair Cards → Preview 5k → Generate & Bind**.
   Scrub the timeline. For the final render, return to the rest pose, click
   **Final 50k**, then **Generate & Bind** again. Both presets set 28 points
   per strand and leave existing curves untouched until you regenerate.

### Try the animated demo

From the repository root, run the builder in a separate Blender process.
It resets the scene and writes a self-contained demo and a still to `dist/`.

```sh
blender -b --factory-startup --disable-autoexec --python-exit-code 1 -P scripts/build_demo.py
```

Open `card2strand-demo.blend` and play frames 1–49. Shape keys on nine cards
drive 5,000 strands. Press **F12** for the Cycles render, or open
`card2strand-preview.png`. The demo includes its texture and runs offline.

### Check the result

- **Flow looks wrong?** Override **Across Strand** with U or V, or use
  **Reverse Roots / Tips**. Without UVs, supply a per-vertex **Float Attribute**
  that varies across each card and stays constant along the strand.
- **Check motion.** Keep the source mesh as the driver. Use **Hide Source Hair**
  to view just the curves. Run **Check Live Binding**. With colliders assigned,
  also run **Check Intersections**. Inspect fast motion between sampled frames.
- **Adjust the look.** Leave **Texture Image** empty to sample each material slot.
  Use **Build / Update Hair Material** for shading edits. Regenerate after
  changing the source texture, UVs, guides or strand geometry.
- **Export.** In **Alembic Export**, choose a frame range and an `.abc` file.
  **Verify Round-Trip** checks the first, middle and last frames.
  In v2.7.0, export the main hair and separate braid to different files.

> **Keep topology stable.** Binding uses evaluated vertex indices. Match viewport
> and render subdivision levels. After replacing the mesh, reordering vertices
> or faces, or changing subdivision, bind again at the rest pose.

## Verification snapshot

The Extension manifest sets **Blender 4.2+** as the minimum. Automated CI
verifies **Blender 4.2.23 LTS**, **4.5.18 LTS**, and **5.3.1** on Linux;
reference character renders used **Blender 5.3.1 / Cycles on Windows**.

| Check | Observed result |
| --- | --- |
| Production coverage | 4 pipelines · 5 real characters |
| Automated regressions | 116 core tests (CI gate `≥88%` total / `≥85%` per-module; measured `93.6%` total, lowest `87.3%`) · 8 Blender suites (measured `82.5%` Blender-side line coverage via `--blender-coverage`) |
| Static QA & typing | `ruff` 0 errors · full-package `mypy` 0 errors (`disallow_untyped_defs = true`, 100% typed across 41 files) |
| Multi-version CI | 3-version `strategy.matrix` in `ci.yml`: Blender 4.2.23 LTS · 4.5.18 LTS · 5.3.1 |
| Generation time | 5k × 28 synthetic preview in ~0.34–0.39 s · 50k × 28 production rigs in ~7–9 s |
| Live binding | ≤ 0.0002 mm root error in the tested poses |
| Animated Alembic | 0.0 m sampled point error · curve and point counts matched · radius present |

Two separate 50k × 28 cold-start benchmarks took **8.840 s** and **9.755 s**.
Timings depend on the mesh, colliders and hardware. Public CI uses procedural
meshes. See [Verification & Benchmarks](docs/VERIFICATION.md) for the external
character tests, methodology and limits.

## Repository structure

```text
card2strand/
├── core/           Geometry, tracing, grooming and color math
└── blender_ops/    Mesh extraction, Geometry Nodes, materials and export
assets/             Brand icon and palette assets (not bundled into add-on ZIPs)
scripts/            Packaging, demo builder and local CI runner
tests/              Core unit tests and headless Blender suites
docs/               Artist and developer guides, benchmarks and roadmap
.github/workflows/  3-version Blender matrix CI and tagged releases
```

## Build, local smoke tests & cloud CI

Card2Strand runs on Blender's bundled Python, NumPy and mathutils.
For core tests outside Blender, use a Python environment with NumPy.
From the repository root, use the first command for core tests and packaging.
For the full run, use the second with the path to your Blender executable.

```sh
python -B scripts/ci_verify.py --core-only --strict-qa
python -B scripts/ci_verify.py --blender /path/to/blender --strict-qa
```

To build just the Extension and legacy packages in `dist/`, run both commands.

```sh
python scripts/build_extension.py
python scripts/build_extension.py --legacy
```

[GitHub Actions CI](https://github.com/springfieldpsk/card2strand-blender/actions/workflows/ci.yml)
runs the core tests, Blender's official `extension validate`, an isolated
`extension install-file` smoke test and all 8 Blender integration suites.
It uploads the cloud-built `-ext.zip` and `-legacy.zip` packages with `SHA256SUMS.txt`.
Pushing a `vX.Y.Z` tag triggers
[release.yml](https://github.com/springfieldpsk/card2strand-blender/actions/workflows/release.yml)
to verify the build and publish a GitHub Release.

## Roadmap · Planned v3.0

[The v3.0 roadmap](docs/ROADMAP.md) focuses on Blender-native workflows.
**These features are planned and are not part of v2.7.0.** UE5 Groom export is out of scope.

- Organize the UI into sub-panels and save per-object recipes and presets for multiple characters.
- Visualize binding and collision diagnostics directly in the 3D Viewport.
- Export main hair and braids together as a pair of Alembic caches, and export native USD hair curves through Blender.

## Documentation & community

- [User Guide](docs/USER_GUIDE.md) — prepare cards, tune the groom and troubleshoot a bind.
- [Architecture & Curve Data](docs/ARCHITECTURE.md) — inspect the pipeline, node binding and attribute domains.
- [Verification & Benchmarks](docs/VERIFICATION.md) — reproduce checks and interpret measurements.
- [Roadmap](docs/ROADMAP.md) — review planned Blender workflows.
- [Changelog](CHANGELOG.md) — find release details and settings for earlier behavior.
- [Contributing](CONTRIBUTING.md) — report a bug, propose a change or run tests.
- [Security](SECURITY.md) — report a vulnerability privately.

## License

Copyright (c) 2026 prsk — [GPL-3.0-or-later](LICENSE).
