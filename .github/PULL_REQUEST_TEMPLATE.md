## Summary

<!-- Explain the problem, the change and what an artist or developer should observe. Link related issues. -->

## Type of change

- [ ] Bug fix
- [ ] Feature or workflow improvement
- [ ] Performance or refactoring
- [ ] Tests, documentation or packaging

## Verification

<!-- Record commands, Blender version and results. Explain any skipped or inapplicable checks. -->

- [ ] `python -B scripts/ci_verify.py --core-only --strict-qa` passes (`ruff`, full `mypy`, all 116+ core tests, `≥88%` total & `≥85%` per-module core coverage).
- [ ] All 8 headless Blender suites pass with `--disable-autoexec`.
- [ ] The extension ZIP passes `extension validate`.
- [ ] Generated hair plays with the add-on disabled and no runtime Python handlers.
- [ ] The change adds no character hardcoding or external dependencies.
- [ ] Fixed-seed results and existing defaults remain compatible, or changes are documented.
- [ ] Examples use redistributable procedural assets and contain no private paths.

## Evidence

<!-- For visual changes, include before/after views at the same pose and seed. For performance, include input size, hardware and comparable timings. -->
