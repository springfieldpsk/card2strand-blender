"""Verify Card2Strand source, installable packages and headless Blender playback."""
from __future__ import annotations

import argparse
import ast
from collections.abc import Iterator
from contextlib import contextmanager
import importlib.util
import json
import os
from pathlib import Path
import py_compile
import shutil
import subprocess
import sys
import tempfile
from time import perf_counter
import zipfile

from build_extension import (
    PKG_DIR,
    ROOT,
    build_zip,
    extract_bl_info_version,
    has_bl_info,
    read_manifest_version,
    read_pyproject_version,
    sha256_file,
)


class Report:
    def __init__(self) -> None:
        self.started: float = perf_counter()
        self.rows: list[tuple[str, str, float]] = []

    @contextmanager
    def step(self, name: str) -> Iterator[None]:
        print(f"\n>>> {name}", flush=True)
        start = perf_counter()
        status = "FAIL"
        try:
            yield
            status = "PASS"
        finally:
            elapsed = perf_counter() - start
            self.rows.append((name, status, elapsed))
            print(f"{status} {name} ({elapsed:.3f}s)", flush=True)

    def summary(self, success: bool) -> None:
        elapsed = perf_counter() - self.started
        status = "PASS" if success else "FAIL"
        rows = [*self.rows, ("Total", status, elapsed)]
        width = max(len(row[0]) for row in rows)
        print(f"\n{'Step':<{width}}  Status  Duration")
        for name, result, seconds in rows:
            print(f"{name:<{width}}  {result:<6}  {seconds:7.3f}s")
        if path := os.environ.get("GITHUB_STEP_SUMMARY"):
            with open(path, "a", encoding="utf-8", newline="\n") as summary:
                print("\n### Card2Strand verification\n\n| Step | Status | Duration |", file=summary)
                print("|---|---|---:|", file=summary)
                for name, result, seconds in rows:
                    print(f"| {name} | {result} | {seconds:.3f}s |", file=summary)


def check_versions(expected: str | None) -> str:
    manifest = read_manifest_version()
    pyproject = read_pyproject_version()
    if pyproject != manifest:
        raise ValueError(
            f"Version mismatch: blender_manifest.toml={manifest!r}, pyproject.toml={pyproject!r}"
        )
    init_path = PKG_DIR / "__init__.py"
    if has_bl_info(init_path.read_text(encoding="utf-8"), filename=str(init_path)):
        raise ValueError(f"{init_path} must not define legacy bl_info for Blender Extensions Platform")
    manifest_text = (PKG_DIR / "blender_manifest.toml").read_text(encoding="utf-8")
    for required in ("copyright", 'license = ["SPDX:GPL-3.0-or-later"]', "[build]"):
        if required not in manifest_text:
            raise ValueError(f"blender_manifest.toml missing required entry: {required}")
    print(
        f"blender_manifest.toml={manifest}, pyproject.toml={pyproject}, "
        "__init__.py bl_info=absent (compliant)",
        flush=True,
    )
    if expected is not None and manifest != expected:
        raise ValueError(f"Version mismatch: manifest={manifest}, expected={expected!r}")
    return manifest


def check_syntax() -> None:
    count = 0
    with tempfile.TemporaryDirectory() as tmp:
        for folder in ("card2strand", "scripts", "tests"):
            for path in sorted((ROOT / folder).rglob("*.py")):
                py_compile.compile(str(path), cfile=str(Path(tmp) / "check.pyc"), doraise=True)
                count += 1
    print(f"Compiled {count} Python files")


def verify_zip(path: Path, extension: bool, expected_version: str | None = None) -> None:
    prefix = "" if extension else "card2strand/"
    required = {prefix + name for name in ("__init__.py", "LICENSE", "README.md")}
    if extension:
        required.add("blender_manifest.toml")
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if missing := required.difference(names):
            raise ValueError(f"{path}: missing {sorted(missing)}")
        if names != sorted(set(names)):
            raise ValueError(f"{path}: duplicate or unsorted entries")
        for name in names:
            parts = name.split("/")
            if (
                not name.startswith(prefix)
                or "\\" in name
                or set(parts) & {"", ".", "..", "__pycache__", "tests"}
                or (name not in required and not name.endswith(".py"))
                or parts[-1].startswith("test_")
            ):
                raise ValueError(f"{path}: unexpected member {name!r}")
        if corrupt := archive.testzip():
            raise ValueError(f"{path}: CRC mismatch in {corrupt}")
        init_src = archive.read(prefix + "__init__.py").decode("utf-8")
        if extension:
            if has_bl_info(init_src, filename=f"{path.name}:__init__.py"):
                raise ValueError(f"{path}: extension __init__.py must not define bl_info")
        else:
            if "card2strand/blender_manifest.toml" in names:
                raise ValueError(f"{path}: legacy ZIP must not include blender_manifest.toml")
            legacy_ver = extract_bl_info_version(init_src, filename=f"{path.name}:{prefix}__init__.py")
            if expected_version is not None and legacy_ver != expected_version:
                raise ValueError(f"{path}: legacy bl_info version {legacy_ver!r} != {expected_version!r}")


def package(dist: Path, version: str) -> Path:
    extension = dist / f"card2strand-{version}-ext.zip"
    legacy = dist / f"card2strand-{version}-legacy.zip"
    archives = (extension, legacy)
    lines = []
    for path in archives:
        is_ext = path == extension
        build_zip(path, extension_layout=is_ext)
        verify_zip(path, extension=is_ext, expected_version=version)
        lines.append(f"{sha256_file(path)}  {path.name}\n")
    sums = dist / "SHA256SUMS.txt"
    with sums.open("w", encoding="ascii", newline="\n") as output:
        output.writelines(lines)
    expected = "".join(f"{sha256_file(path)}  {path.name}\n" for path in archives)
    if sums.read_bytes() != expected.encode("ascii"):
        raise ValueError(f"Checksum verification failed for {sums}")
    print("".join(lines), end="")
    return extension


# These expressions run in separate Blender processes, outside the source tree.
# Compare the actual float32 position buffers, including the intermediate frame.
SAMPLE = """
from array import array
from pathlib import Path
import bpy
import os
import sys

def sample(frame):
    bpy.context.scene.frame_set(frame)
    hair = bpy.data.objects["Smoke Hair"]
    data = hair.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    assert (len(data.curves), len(data.points)) == (256, 256 * 16)
    positions = array("f", [0]) * (len(data.points) * 3)
    data.attributes["position"].data.foreach_get("vector", positions)
    return positions.tobytes()
"""

INSTALLED_SMOKE = SAMPLE + r"""
import math
import re

# Factory startup ignores the preferences saved by install-file -e.
module = "bl_ext.user_default.card2strand"
assert bpy.ops.preferences.addon_enable(module=module) == {"FINISHED"}
installed = Path(os.environ["BLENDER_USER_EXTENSIONS"]) / "user_default" / "card2strand"
origin = Path(sys.modules[module].__file__).resolve()
assert origin == (installed / "__init__.py").resolve() and "card2strand" not in sys.modules, origin
ops = bpy.ops.card2strand
for op in (ops.analyze_cards, ops.generate, ops.audit, ops.export_alembic):
    op.get_rna_type()
print("[OK] Installed operators:", origin)

scene = bpy.context.scene
scene.frame_start, scene.frame_end = 1, 3
vertices, faces, uvs = [], [], []
for row in range(33):
    t = row / 32
    for col in range(5):
        u = col / 4
        vertices.append((.04 * (u - .5), -.09 - .012 * math.sin(math.pi * t), .08 - .26 * t))
        uvs.append((u, 1 - t))
        i = row * 5 + col
        if row and col:
            faces.append((i - 6, i - 1, i, i - 5))
mesh = bpy.data.meshes.new("Ribbon")
mesh.from_pydata(vertices, [], faces)
mesh.update()
uv = mesh.uv_layers.new(name="UVMap")
for loop in mesh.loops:
    uv.uv[loop.index].vector = uvs[loop.vertex_index]
card = bpy.data.objects.new("Card", mesh)
scene.collection.objects.link(card)
card.shape_key_add(name="Basis")
sway = card.shape_key_add(name="Sway")
for point, (_, v) in zip(sway.data, uvs):
    point.co.x += .04 * (1 - v)**2
for frame, value in ((1, 0.), (3, 1.)):
    sway.value = value
    sway.keyframe_insert("value", frame=frame)
scene.frame_set(1)

s = scene.card2strand
s.source_mesh = card
s.head_center_obj = bpy.data.objects.new("Center", None)
scene.collection.objects.link(s.head_center_obj)
s.n_strands, s.points_per_strand = 256, 16
s.output_name = "Smoke Hair"
s.create_material = False
assert ops.analyze_cards() == {"FINISHED"}, s.last_status
assert ops.generate() == {"FINISHED"}, s.last_status
assert any(mod.type == "NODES" and mod.show_viewport for mod in s.export_curves_obj.modifiers)
samples = {}
for frame in (1, 2, 3):
    samples[frame] = sample(frame)
    Path(f"frame-{frame}.bin").write_bytes(samples[frame])
    if frame in (1, 3):
        assert ops.audit() == {"FINISHED"}, s.last_status
        match = re.match(r"root error ([\d.]+) mm \| 0 folds\b", s.last_status)
        assert match and float(match[1]) < .01, s.last_status
        print(f"[OK] F{frame}: {s.last_status}")
assert samples[1] != samples[3], "Shape key did not move the evaluated hair"
assert bpy.ops.wm.save_as_mainfile(filepath=str(Path("smoke.blend").resolve())) == {"FINISHED"}

abc = Path("smoke.abc").resolve()
s.alembic_filepath = str(abc)
s.alembic_use_scene_range = True
s.alembic_verify = True
assert ops.export_alembic() == {"FINISHED"}, s.last_status
assert abc.stat().st_size > 0, s.last_status
assert "verified 256 curves at [1, 2, 3], radius=OK" in s.last_status, s.last_status
print("[OK] Alembic round trip:", s.last_status)
"""

NATIVE_SMOKE = SAMPLE + """
assert "BLENDER_USER_EXTENSIONS" not in os.environ
smoke_blend = str(Path("smoke.blend").resolve())
assert bpy.ops.wm.open_mainfile(filepath=smoke_blend, use_scripts=False) == {"FINISHED"}
assert not hasattr(bpy.context.scene, "card2strand")
assert "card2strand" not in sys.modules and "bl_ext.user_default.card2strand" not in sys.modules
for frame in (1, 2, 3):
    assert sample(frame) == Path(f"frame-{frame}.bin").read_bytes(), f"Native playback differs at F{frame}"
print("[OK] Add-on disabled: Geometry Nodes positions identical at F1, F2 and F3")
"""


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def run_static_qa(report: Report, *, strict: bool) -> None:
    if _has_module("ruff"):
        with report.step("Static lint (ruff)"):
            subprocess.run(
                [sys.executable, "-B", "-m", "ruff", "check", "card2strand", "scripts", "tests"],
                cwd=ROOT,
                check=True,
            )
    elif strict:
        raise ValueError("ruff is required with --strict-qa (pip install ruff)")

    if _has_module("mypy"):
        with report.step("Type check (mypy)"):
            subprocess.run(
                [sys.executable, "-B", "-m", "mypy", "card2strand", "scripts"],
                cwd=ROOT,
                check=True,
            )
    elif strict:
        raise ValueError("mypy is required with --strict-qa (pip install mypy)")


def _check_per_module_coverage(cov_json_path: Path, min_module_coverage: float) -> None:
    data = json.loads(cov_json_path.read_text(encoding="utf-8"))
    files = data.get("files", {})
    core_scores: list[tuple[float, str]] = []
    for raw_path, entry in files.items():
        norm_path = str(raw_path).replace("\\", "/")
        if "/card2strand/core/" not in f"/{norm_path}":
            continue
        summary = entry.get("summary", {})
        pct = float(summary.get("percent_covered", 0.0))
        core_scores.append((pct, norm_path))

    if not core_scores:
        raise ValueError(f"No card2strand/core/ modules found in coverage report {cov_json_path}")

    core_scores.sort(key=lambda item: (item[0], item[1]))
    lowest_pct, lowest_name = core_scores[0]
    print(
        f"Lowest core module coverage: {lowest_name} ({lowest_pct:.1f}% vs floor {min_module_coverage:.1f}%)",
        flush=True,
    )
    failing = [(name, pct) for pct, name in core_scores if pct < min_module_coverage]
    if failing:
        details = ", ".join(f"{name}={pct:.1f}%" for name, pct in failing)
        raise ValueError(
            f"Core modules below {min_module_coverage:.1f}% coverage floor: {details}"
        )


def run_core_tests(
    report: Report,
    *,
    strict: bool,
    min_coverage: float,
    min_module_coverage: float,
) -> None:
    use_cov = _has_module("coverage")
    if strict and not use_cov:
        raise ValueError("coverage is required with --strict-qa (pip install coverage)")

    with report.step("Core unit tests" + (" + coverage" if use_cov else "")):
        if use_cov:
            with tempfile.TemporaryDirectory(prefix="card2strand-cov-") as tmp:
                cov_file = Path(tmp) / ".coverage"
                cov_json = Path(tmp) / "cov.json"
                env = os.environ.copy()
                env["COVERAGE_FILE"] = str(cov_file)
                subprocess.run(
                    [
                        sys.executable, "-B", "-m", "coverage", "run",
                        "-m", "unittest", "discover", "-s", "tests", "-p", "test_core_*.py",
                    ],
                    cwd=ROOT,
                    env=env,
                    check=True,
                )
                cmd = [sys.executable, "-B", "-m", "coverage", "report", "--sort=cover"]
                if min_coverage > 0:
                    cmd.append(f"--fail-under={min_coverage:g}")
                subprocess.run(cmd, cwd=ROOT, env=env, check=True)
                subprocess.run(
                    [sys.executable, "-B", "-m", "coverage", "json", "-o", str(cov_json)],
                    cwd=ROOT,
                    env=env,
                    check=True,
                )
                if min_module_coverage > 0:
                    _check_per_module_coverage(cov_json, min_module_coverage)
        else:
            subprocess.run(
                [
                    sys.executable, "-B", "-m", "unittest",
                    "discover", "-s", "tests", "-p", "test_core_*.py",
                ],
                cwd=ROOT,
                check=True,
            )


def blender_env(root: Path) -> dict[str, str]:
    env = os.environ.copy()
    env.pop("BLENDER_USER_EXTENSIONS", None)
    env.pop("PYTHONPATH", None)
    config = root / "config"
    config.mkdir(parents=True, exist_ok=True)
    env.update(BLENDER_USER_RESOURCES=str(root), BLENDER_USER_CONFIG=str(config))
    return env


BLENDER_TRACE_RUNNER = r"""
import json
import os
import runpy
import sys

argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
target_abs = os.path.abspath(argv[0])
target_norm = os.path.normcase(target_abs)
target_prefix = target_norm if target_norm.endswith(os.sep) else target_norm + os.sep
out_json, suite_script = argv[1], os.path.abspath(argv[2])
suite_dir = os.path.dirname(suite_script)
if suite_dir not in sys.path:
    sys.path.insert(0, suite_dir)

_MISSING = object()
file_cache = {}
hits = {}

def trace_call(frame, event, arg):
    if event != "call":
        return None
    filename = frame.f_code.co_filename
    rel = file_cache.get(filename, _MISSING)
    if rel is _MISSING:
        if filename.startswith("<"):
            rel = None
        else:
            abs_path = os.path.abspath(filename)
            norm = os.path.normcase(abs_path)
            if norm.startswith(target_prefix):
                rel = os.path.relpath(abs_path, target_abs).replace(os.sep, "/")
                if rel.startswith("core/"):
                    rel = None
                else:
                    hits.setdefault(rel, set())
            else:
                rel = None
        file_cache[filename] = rel
    if rel is None:
        return None
    bucket = hits[rel]
    def trace_line(f, ev, _arg):
        if ev == "line":
            bucket.add(f.f_lineno)
        return trace_line
    return trace_line

sys.settrace(trace_call)
try:
    runpy.run_path(suite_script, run_name="__main__")
finally:
    sys.settrace(None)
    payload = {rel: sorted(lines) for rel, lines in sorted(hits.items())}
    with open(out_json, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(payload, fh)
"""


def _is_type_checking(test: ast.expr) -> bool:
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
    )


def _executable_lines(path: Path) -> set[int]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    lines: set[int] = set()

    def walk(stmts: list[ast.stmt], *, doc_ok: bool) -> None:
        for idx, node in enumerate(stmts):
            if (
                doc_ok
                and idx == 0
                and isinstance(node, ast.Expr)
                and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)
            ):
                continue
            if isinstance(node, ast.If) and _is_type_checking(node.test):
                walk(node.orelse, doc_ok=False)
                continue
            lines.add(node.lineno)
            inner_doc = isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            body = getattr(node, "body", None)
            if isinstance(body, list):
                walk(body, doc_ok=inner_doc)
            for attr in ("orelse", "finalbody"):
                branch = getattr(node, attr, None)
                if isinstance(branch, list):
                    walk(branch, doc_ok=False)
            for handler in getattr(node, "handlers", ()):
                walk(handler.body, doc_ok=False)
            for case in getattr(node, "cases", ()):
                walk(case.body, doc_ok=False)

    walk(tree.body, doc_ok=True)
    return lines


def _report_blender_coverage(pkg_root: Path, cov_files: list[Path]) -> None:
    merged: dict[str, set[int]] = {}
    for cov_file in cov_files:
        if not cov_file.is_file():
            continue
        data: dict[str, list[int]] = json.loads(cov_file.read_text(encoding="utf-8"))
        for rel, line_nums in data.items():
            merged.setdefault(rel, set()).update(line_nums)

    rows: list[tuple[str, int, int, float]] = []
    total_stmts = total_hit = 0
    for path in sorted(pkg_root.rglob("*.py")):
        rel = path.relative_to(pkg_root).as_posix()
        if rel.startswith("core/") or "/__pycache__/" in f"/{rel}":
            continue
        stmts = _executable_lines(path)
        hit = len(stmts & merged.get(rel, set()))
        n_stmts = len(stmts)
        pct = (100.0 * hit / n_stmts) if n_stmts else 100.0
        rows.append((f"card2strand/{rel}", n_stmts, hit, pct))
        total_stmts += n_stmts
        total_hit += hit

    total_pct = (100.0 * total_hit / total_stmts) if total_stmts else 100.0
    width = max([len("File"), *(len(r[0]) for r in rows)])
    print(f"\n{'File':<{width}}  Stmts   Hit   Cover")
    print(f"{'-' * width}  -----  ----  ------")
    for rel, n_stmts, hit, pct in rows:
        print(f"{rel:<{width}}  {n_stmts:5d}  {hit:4d}  {pct:5.1f}%")
    print(f"{'-' * width}  -----  ----  ------")
    print(f"{'TOTAL':<{width}}  {total_stmts:5d}  {total_hit:4d}  {total_pct:5.1f}%", flush=True)
    if summary_path := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary_path, "a", encoding="utf-8", newline="\n") as summary:
            print("\n#### Blender integration coverage\n\n| File | Stmts | Hit | Cover |", file=summary)
            print("|---|---:|---:|---:|", file=summary)
            for rel, n_stmts, hit, pct in rows:
                print(f"| `{rel}` | {n_stmts} | {hit} | {pct:.1f}% |", file=summary)
            print(f"| **TOTAL** | **{total_stmts}** | **{total_hit}** | **{total_pct:.1f}%** |", file=summary)


def blender_checks(
    args: argparse.Namespace, archive: Path, version: str, report: Report, work: Path
) -> None:
    with report.step("Extension validate"):
        binary = args.blender or shutil.which("blender")
        if not binary:
            raise ValueError("Blender not found. Supply --blender PATH or use --core-only.")
        base = [str(Path(binary).expanduser().resolve()), "-b", "--factory-startup"]
        installed = blender_env(work / "profile")
        extensions = work / "extensions"
        extensions.mkdir()
        installed["BLENDER_USER_EXTENSIONS"] = str(extensions)

        def run(env: dict[str, str], *command: str | Path) -> None:
            subprocess.run([*base, *command], cwd=work, env=env, check=True)

        run(installed, "--command", "extension", "validate", archive)

    with report.step("Official extension build"):
        store_out = work / "store"
        store_out.mkdir()
        run(
            installed, "--command", "extension", "build",
            "--source-dir", ROOT / "card2strand", "--output-dir", store_out,
        )
        built_zip = store_out / f"card2strand-{version}.zip"
        if not built_zip.is_file() or not built_zip.stat().st_size:
            raise ValueError(f"Expected built extension archive missing or empty: {built_zip}")
        run(installed, "--command", "extension", "validate", built_zip)

    python_flags = ("--disable-autoexec", "--python-exit-code", "1")
    if not args.skip_install_smoke:
        with report.step("Isolated extension install"):
            run(installed, "--command", "extension", "install-file", "-r", "user_default", "-e", archive)
        with report.step("Installed operators and Alembic"):
            run(installed, *python_flags, "--python-expr", INSTALLED_SMOKE)
        with report.step("Native GN reload"):
            run(blender_env(work / "native"), *python_flags, "--python-expr", NATIVE_SMOKE)

    # Blender can write bytecode even when its parent was launched with -B.
    with report.step("Discover Blender suites"):
        env = blender_env(work / "integration")
        suites = sorted((ROOT / "tests").glob("test_blender_*.py"))
        if not suites:
            raise ValueError("No test_blender_*.py suites found")
        ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
        for folder in ("card2strand", "tests"):
            shutil.copytree(ROOT / folder, work / folder, ignore=ignore)
    cov_files: list[Path] = []
    tracer_script: Path | None = None
    if args.blender_coverage:
        tracer_script = work / "_run_with_trace.py"
        tracer_script.write_text(BLENDER_TRACE_RUNNER, encoding="utf-8", newline="\n")
    for suite in suites:
        with report.step(suite.name):
            if tracer_script is not None:
                cov_out = work / f".cov-{suite.stem}.json"
                cov_files.append(cov_out)
                run(
                    env,
                    *python_flags,
                    "-P",
                    tracer_script,
                    "--",
                    work / "card2strand",
                    cov_out,
                    work / "tests" / suite.name,
                )
            else:
                run(env, *python_flags, "-P", work / "tests" / suite.name)
    if args.blender_coverage:
        with report.step("Blender integration coverage"):
            _report_blender_coverage(work / "card2strand", cov_files)

    if args.with_demo:
        with report.step("Headless demo"):
            script = work / "scripts" / "build_demo.py"
            script.parent.mkdir()
            shutil.copy2(ROOT / "scripts" / script.name, script)
            run(env, *python_flags, "-P", script)
            for name in ("card2strand-demo.blend", "card2strand-preview.png"):
                if not (work / "dist" / name).stat().st_size:
                    raise ValueError(f"Empty demo output: {name}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--blender", type=Path, metavar="PATH", help="Blender executable (default: search PATH)"
    )
    parser.add_argument("--core-only", action="store_true", help="Skip all Blender steps")
    parser.add_argument("--expected-version", metavar="X.Y.Z", help="Require this exact package version")
    parser.add_argument("--skip-install-smoke", action="store_true", help="Skip install and native reload")
    parser.add_argument(
        "--with-demo", action="store_true", help="Also build and render the demo in isolation"
    )
    parser.add_argument(
        "--blender-coverage",
        action="store_true",
        help="Collect executed-line coverage for card2strand Blender modules across test_blender_*.py suites",
    )
    parser.add_argument(
        "--strict-qa",
        action="store_true",
        help="Require ruff, mypy, and coverage checks to run and pass",
    )
    parser.add_argument(
        "--min-coverage",
        type=float,
        default=88.0,
        metavar="PCT",
        help="Minimum core branch/statement coverage percentage when coverage is installed",
    )
    parser.add_argument(
        "--min-module-coverage",
        type=float,
        default=85.0,
        metavar="PCT",
        help="Minimum per-module coverage percentage for card2strand/core/ when coverage is installed",
    )
    parser.add_argument("--dist-dir", type=Path, default=ROOT / "dist", metavar="PATH")
    args = parser.parse_args()
    report = Report()
    success = False
    try:
        with report.step("Version sync"):
            version = check_versions(args.expected_version)
        with report.step("Python syntax"):
            check_syntax()
        run_static_qa(report, strict=args.strict_qa)
        run_core_tests(
            report,
            strict=args.strict_qa,
            min_coverage=args.min_coverage,
            min_module_coverage=args.min_module_coverage,
        )
        with report.step("ZIP layouts and SHA-256"):
            archive = package(args.dist_dir.expanduser().resolve(), version)
        if not args.core_only:
            with tempfile.TemporaryDirectory(prefix="card2strand-") as tmp:
                blender_checks(args, archive, version, report, Path(tmp))
        success = True
    except subprocess.CalledProcessError as exc:
        print(f"Command failed with exit code {exc.returncode}. See output above.", file=sys.stderr)
        return 1
    except (OSError, ValueError, py_compile.PyCompileError, zipfile.BadZipFile) as exc:
        print(f"Verification failed: {exc}", file=sys.stderr)
        return 1
    finally:
        report.summary(success)
    return 0


if __name__ == "__main__":
    sys.exit(main())
