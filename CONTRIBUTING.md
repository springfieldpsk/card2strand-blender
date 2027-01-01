# Contributing to Card2Strand

English | [简体中文](CONTRIBUTING.zh-CN.md)

Artists, technical artists and developers are welcome. A small procedural scene that exposes a misplaced root can be as useful as a patch. We work on converting hair cards to native Blender hair, keeping live grooms attached during animation, shading in Cycles and exchanging evaluated curves.

Start with the [artist guide](docs/USER_GUIDE.md) for a workflow question or the [architecture](docs/ARCHITECTURE.md) for data formats. Search [existing issues](https://github.com/springfieldpsk/card2strand-blender/issues) before filing a bug or proposing a change. Follow the [security policy](SECURITY.md) for vulnerabilities.

## Four engineering invariants

1. **Zero character hardcoding.** Use geometry, measured scale, material slots and explicit user inputs. Avoid branches on character, bone, file or material names. Reproduce edge cases with synthetic cards and include a control case that should remain unchanged.
2. **Zero extra dependencies.** Use Python's standard library and the NumPy and Blender APIs shipped with Blender. Keep generation offline. A standalone Python interpreter needs NumPy to run the core tests.
3. **Zero runtime Python frame handlers.** Author the result with Python. Save playback and shading as native Geometry Nodes and Cycles graphs. A generated scene must work after disabling the add-on and reopening with `--disable-autoexec`.
4. **Deterministic, backward-compatible defaults.** Respect the seed, stable ordering, existing property identifiers and saved attributes. Test the unchanged path when adding an option. Document any intentional difference and how to reproduce the previous result.

## Set up a development checkout

Fork [the repository](https://github.com/springfieldpsk/card2strand-blender), create a topic branch and run commands from its root. Use a Python environment with NumPy for core work and a Blender build with Alembic support for integration tests. The manifest declares Blender 4.2 as the minimum. The v2.7.0 reference runs used Blender 5.3.1.

### Run the checks

The verification runner supports a fast core pass and a full pass. Both build the packages in `dist/`. The full run also validates the extension and tests an isolated installation. Replace `/path/to/blender` with your Blender executable.

```sh
python -B scripts/ci_verify.py --core-only --strict-qa
python -B scripts/ci_verify.py --blender /path/to/blender --strict-qa
```

To run directly, use discovery for all core tests or narrow the filename pattern. Start each Blender suite in a fresh background process. The tests reset scene data and must stay separate from production scenes.

```sh
python -B -m unittest discover -s tests -p "test_core_*.py"
python -B -m unittest discover -s tests -p "test_core_archetypes.py" -v
blender -b --factory-startup --disable-autoexec --python-exit-code 1 -P tests/test_blender_live.py
blender -b --factory-startup --disable-autoexec --python-exit-code 1 -P tests/test_blender_archetypes.py
```

The [verification report](docs/VERIFICATION.md) lists all eight Blender suites and explains the measurements. For changes to binding or export, check a moving pose and a saved scene reopened without the add-on.

### Build and validate

```sh
python -B scripts/build_extension.py
python -B scripts/build_extension.py --legacy
blender -b --factory-startup --command extension validate dist/card2strand-2.7.0-ext.zip
```

Use the version in [the manifest](card2strand/blender_manifest.toml) when validating another release. Install only one package variant for manual testing.

## Where changes belong

| Location | Responsibility |
| --- | --- |
| `card2strand/core/` | Keep this layer strictly `bpy`-free. Implement array algorithms here and test them with `unittest` outside Blender. |
| `card2strand/blender_ops/` | Extract evaluated geometry, build data-blocks and node graphs, manage scene state and perform file I/O. Restore temporary state even on failure. |
| `card2strand/operators.py` | Coordinate actions, validate inputs and report actionable errors. |
| `card2strand/properties.py`, `ui.py`, `translations.py` | Keep identifiers, units, UI visibility and translated labels consistent. |
| `tests/` | Put geometry regressions in `test_core_*.py` and Blender behavior in `test_blender_*.py`. Construct fixtures in code. |

Follow [.editorconfig](.editorconfig). Keep the diff focused and exclude build products, personal paths, third-party models and production textures.

## Before opening a pull request

- [ ] Explain the problem and link the relevant issue. Describe the expected effect on existing scenes.
- [ ] Include a minimal regression test and report commands, versions and results. Identify any checks you could not run.
- [ ] For visual changes, compare matching views, seed, density and pose. For speed changes, separate cold-start timings from repeat runs.
- [ ] Review the four invariants, update affected documentation and check `git diff --check`.
- [ ] Confirm you have the right to share every contribution and attachment.

Contributions are licensed under the project's [GNU GPL version 3 or later](LICENSE) (`GPL-3.0-or-later`). The maintainer is **prsk**.
