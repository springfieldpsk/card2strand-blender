# AGENTS.md — Card2Strand Hair Generator

This document defines the mandatory engineering rules, architecture boundaries, verification gates, and workflow constraints for coding agents working in this repository.

## 1. Project Overview

**Card2Strand Hair Generator** is an open-source (`GPL-3.0-or-later`) Blender **4.2+ – 5.3+** extension (`extensions.blender.org`-compliant) that converts polygon hair cards into live, volumetric Blender `Curves` powered by native Geometry Nodes (`Hair • Surface Follow`) and Cycles `Principled Hair BSDF`.

- **Single source of version/metadata truth**: `card2strand/blender_manifest.toml`
- **Dev & QA configuration**: `pyproject.toml` (development-only; never bundled into the extension)
- **Human contributor guide & architecture**: `CONTRIBUTING.md`, `docs/ARCHITECTURE.md`, `docs/VERIFICATION.md`

---

## 2. Non-Negotiable Engineering Invariants

1. **Zero character or asset hardcoding.**
   - Never branch on character names, object/mesh/bone/material/file names, island indices, or asset-specific coordinates.
   - Solve generalization issues with normalized head scale, mesh topology, material slots, and explicit user parameters. Add a synthetic regression test plus an unchanged control case.
2. **Zero third-party runtime dependencies.**
   - Code inside `card2strand/` may import **only** Python standard library, `numpy`, and Blender built-in modules (`bpy`, `bmesh`, `mathutils`).
   - Keep runtime execution 100% offline. No network calls, no `pip install`, no auto-updaters, no external wheels.
3. **Zero runtime Python frame handlers.**
   - Live animation tracking, collision push-out, and shading must be authored as native **Geometry Nodes** and **Cycles** node graphs.
   - Every generated `.blend` must play back and render identically after disabling the add-on and reopening with `--disable-autoexec`.
4. **Determinism & backward compatibility.**
   - Preserve deterministic seeded RNG behavior, stable tie-breaking, existing RNA property identifiers (`properties.py`), `c2s_*` custom properties, GN socket names, curve attribute names, and module-level re-exports.
   - New algorithmic behaviors should preserve existing defaults or expose opt-in toggles.
5. **Blender Extensions Platform (`extensions.blender.org`) compliance.**
   - **Never** define `bl_info` in `card2strand/__init__.py` (`scripts/build_extension.py --legacy` synthesizes it inside legacy ZIPs from `blender_manifest.toml`).
   - Use **relative imports only** inside `card2strand/` (never `import card2strand...`, which fails under `bl_ext.<repo>.card2strand`).
   - Keep `blender_manifest.toml` valid for `blender --command extension validate`: `schema_version = "1.0.0"`, `tagline` and `[permissions]` values ≤ 64 characters with **no trailing period**, `SPDX:GPL-3.0-or-later`, `copyright`, and `[build]` exclusions.
   - Avoid Blender 6.0 deprecation warnings: guard `use_nodes = True` checks with `if mat.node_tree is None:` / `if world.node_tree is None:`.
   - Never commit personal/absolute local file paths, third-party copyrighted character assets, or raw production textures.

---

## 3. Repository Layout & Module Boundaries

| Path | Ownership & Rules |
| --- | --- |
| `card2strand/core/` | **Strictly `bpy`-free** pure-NumPy algorithms (optional `mathutils` acceleration only with pure-NumPy fallback). Must run under standalone Python + NumPy. |
| `card2strand/core/geometry.py` | Public façade re-exporting `CardMesh` and all spatial/island symbols from `spatial.py` (BVH/KDTree/normals) and `islands.py` (connected components, seam clustering, `classify_hair_islands`). Keep `__all__` intact. |
| `card2strand/core/generator.py` + `card_guide.py`, `regions.py` + `region_layout.py`, `crown.py` + `crown_splice.py`, `isoline.py`, `braid.py`, `guides.py`, `silhouette.py`, `strand_volume.py`, `fringe_layers.py`, `pigment.py`, `color_sampling.py` | Core geometry, card guides, layout/tracing, bundling, crown/splice/braid synthesis, and pigment calibration. Keep re-exports intact in `generator.py`, `regions.py`, and `crown.py`. |
| `card2strand/blender_ops/` | Blender-side extraction, GN graph construction, live binding, clearance (`clearance.py` + `clearance_drape.py`), materials, and Alembic I/O. Always restore temporary scene/modifier/frame state in `try ... finally`. |
| `card2strand/blender_ops/surface_follow.py` + `surface_collision_gn.py` | Native Geometry Nodes `Surface Follow` and stateless raycast live collision pass. Re-export `set_live_collision_enabled` and `_live_collision` from `surface_follow.py`. |
| `card2strand/blender_ops/live_groom.py` + `live_audit.py` + `live_braid.py` + `live_crown.py` | Live groom orchestration, bind audit/volume pre-screen, braid object creation, and crown clearance. **Important**: `live_groom.py` must keep re-exporting `_read`, `_evaluated`, `_prescreen_volume`, `_polish_volume`, `audit_live`, `check_source`, `_clear_crown`, and `comb_dome`, and route `_bind` / `audit_live` through `live_groom` globals so `unittest.mock.patch.object(live_groom, ...)` tests continue to intercept calls. |
| `card2strand/operators.py` + `operator_utils.py` | Blender `Operator` classes (`CLASSES`) and shared extraction/material/audit helpers. |
| `card2strand/properties.py`, `ui.py`, `translations.py` | Scene RNA properties, Sidebar UI (`View3D > Sidebar > Card2Strand`), and English / `zh_HANS` translations. Keep translation keys deduplicated and `{...}` placeholders intact. |
| `scripts/` | `build_extension.py` (dual-layout deterministic packager), `ci_verify.py` (unified QA/CI runner), `build_demo.py` (procedural demo generator). |
| `tests/test_core_*.py` | Fast, zero-Blender unit, property-based/oracle, and packaging/i18n tests. |
| `tests/test_blender_*.py` | Headless Blender integration & regression suites (`--factory-startup --disable-autoexec --python-exit-code 1`). |

### Modularity Rule
- Keep new and refactored modules focused and cohesive (prefer ~150–450 lines per module). Decompose large pipelines into dedicated helper functions or submodules rather than growing monolithic 600+ line files.

---

## 4. Coding, Typing & Performance Standards

- **Formatting & Linting**: Conform strictly to `pyproject.toml` (`target-version = "py310"`, `line-length = 110`, LF `\n` line endings, sorted imports). Run `ruff` and `mypy` before finishing any code edit.
- **Type Annotations**: Include `from __future__ import annotations` and complete Python 3.10+ parameter/return type hints on **100% of functions and methods** across `card2strand/` and `scripts/` (`disallow_untyped_defs = true` is enforced globally in `pyproject.toml`). Keep `mypy card2strand scripts` at **0 errors**.
- **Performance & Honest Comments**:
  - Vectorize hot array paths in pure NumPy (avoid per-vertex or per-face Python loops on dense meshes).
  - Never label a hybrid or Python loop as "fully vectorized"; accurately describe C++ `mathutils` fast paths, vectorized NumPy paths, and bounded-memory chunk fallbacks.
  - When optimizing hot paths, benchmark before/after on realistic scales and verify exact numerical/topological parity.
- **No Bytecode Pollution**: Always invoke Python with `-B` and `PYTHONDONTWRITEBYTECODE=1`. Never commit `__pycache__/`, `*.pyc`, `.coverage`, `.ruff_cache/`, `.mypy_cache/`, or `dist/`.

---

## 5. Mandatory Verification Workflow

Run commands from the repository root with `PYTHONDONTWRITEBYTECODE=1`.

### Fast Core + Static QA Loop (Required for every code change, < 5s)
```sh
python -B scripts/ci_verify.py --core-only --strict-qa
```
This enforces:
1. Manifest/version sync (`blender_manifest.toml` == `pyproject.toml`) and absence of legacy `bl_info` in `card2strand/__init__.py`
2. Full `py_compile` syntax check
3. `ruff check card2strand scripts tests` (**0 errors**)
4. `mypy card2strand scripts` (**0 errors**, global `disallow_untyped_defs = true` across all package & script modules)
5. All `tests/test_core_*.py` suites under `coverage` (CI gate defaults: `--min-coverage 88` total and `--min-module-coverage 85` per module)
6. Deterministic `-ext.zip` and `-legacy.zip` build, layout, and `SHA256SUMS.txt` verification

### Full Blender Integration & Store Validation (Required when touching `blender_ops/`, `operators*`, `properties.py`, `ui.py`, `translations.py`, `blender_manifest.toml`, or core geometry affecting Blender output)
```sh
python -B scripts/ci_verify.py --blender "<path-to-blender>" --expected-version 2.7.0 --strict-qa --blender-coverage
```
This additionally validates:
- `blender --command extension validate` on the extension archive
- Official `blender --command extension build` + `validate`
- Isolated `extension install-file` (never mutating the user's Blender profile)
- Installed operator smoke + Alembic round-trip verification
- Native Geometry Nodes playback after reopening with add-on disabled (`--disable-autoexec`)
- All 8 `tests/test_blender_*.py` suites plus Blender-side executed-line coverage reporting (`--blender-coverage`)

### Multi-Version Compatibility
- `blender_version_min = "4.2.0"` is empirically verified on CI across **Blender 4.2 LTS**, **4.5 LTS**, and **5.3+**. Do not introduce Blender 5.x-only API calls without a clean 4.2+ compatibility path.

---

## 6. Testing, Documentation & Git Hygiene

- **Test Placement**:
  - Put mathematical, topological, property-based/oracle, packaging, and i18n checks in `tests/test_core_*.py` so contributors get sub-second feedback without Blender.
  - Put GN binding, modifier evaluation, shader, and Alembic checks in `tests/test_blender_*.py` using purely procedural fixtures built in code.
- **Bilingual Documentation**:
  - Root and `docs/` Markdown files maintain paired English (`*.md`) and Simplified Chinese (`*.zh-CN.md`) versions. Update both when changing user-facing workflows, CLI arguments, or architecture.
- **Scope Discipline**:
  - Future roadmap items listed in `docs/ROADMAP.md` (e.g., v3.0 features) are **out of scope** unless explicitly requested by the user.
- **Git & Local Workspace Safety**:
  - Respect `.gitignore` and local `.git/info/exclude` (never commit, stage, modify, or delete locally excluded untracked folders such as `video/`).
  - Never modify external reference libraries or the user's default Blender user preferences directory.
  - Keep commits atomic and `git status` clean before handoff.
  - **Never** push to remotes, force-push, rewrite published history, or create/overwrite GitHub tags or releases unless explicitly instructed by the user.
