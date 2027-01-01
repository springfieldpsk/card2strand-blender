"""Verify Card2Strand source, installable packages and headless Blender playback."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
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
    ROOT, build_zip, read_bl_info_version, read_manifest_version, sha256_file,
)


class Report:
    def __init__(self):
        self.started = perf_counter()
        self.rows = []

    @contextmanager
    def step(self, name):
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

    def summary(self, success):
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
    manifest, legacy = read_manifest_version(), read_bl_info_version()
    print(f"blender_manifest.toml={manifest}, bl_info={legacy}", flush=True)
    if manifest != legacy or (expected is not None and manifest != expected):
        raise ValueError(f"Version mismatch: manifest={manifest}, bl_info={legacy}, expected={expected!r}")
    return manifest


def check_syntax():
    count = 0
    with tempfile.TemporaryDirectory() as tmp:
        for folder in ("card2strand", "scripts", "tests"):
            for path in sorted((ROOT / folder).rglob("*.py")):
                py_compile.compile(str(path), cfile=str(Path(tmp) / "check.pyc"), doraise=True)
                count += 1
    print(f"Compiled {count} Python files")


def verify_zip(path: Path, extension: bool):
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


def package(dist: Path, version: str) -> Path:
    extension = dist / f"card2strand-{version}-ext.zip"
    legacy = dist / f"card2strand-{version}-legacy.zip"
    archives = (extension, legacy)
    lines = []
    for path in archives:
        build_zip(path, extension_layout=path == extension)
        verify_zip(path, extension=path == extension)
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
assert abc.stat().st_size > 0 and "verified 256 curves at [1, 2, 3], radius=OK" in s.last_status, s.last_status
print("[OK] Alembic round trip:", s.last_status)
"""

NATIVE_SMOKE = SAMPLE + """
assert "BLENDER_USER_EXTENSIONS" not in os.environ
assert bpy.ops.wm.open_mainfile(filepath=str(Path("smoke.blend").resolve()), use_scripts=False) == {"FINISHED"}
assert not hasattr(bpy.context.scene, "card2strand")
assert "card2strand" not in sys.modules and "bl_ext.user_default.card2strand" not in sys.modules
for frame in (1, 2, 3):
    assert sample(frame) == Path(f"frame-{frame}.bin").read_bytes(), f"Native playback differs at F{frame}"
print("[OK] Add-on disabled: Geometry Nodes positions identical at F1, F2 and F3")
"""


def blender_env(root: Path) -> dict[str, str]:
    env = os.environ.copy()
    env.pop("BLENDER_USER_EXTENSIONS", None)
    env.pop("PYTHONPATH", None)
    config = root / "config"
    config.mkdir(parents=True, exist_ok=True)
    env.update(BLENDER_USER_RESOURCES=str(root), BLENDER_USER_CONFIG=str(config))
    return env


def blender_checks(args, archive: Path, report: Report, work: Path):
    with report.step("Extension validate"):
        binary = args.blender or shutil.which("blender")
        if not binary:
            raise ValueError("Blender not found. Supply --blender PATH or use --core-only.")
        base = [str(Path(binary).expanduser().resolve()), "-b", "--factory-startup"]
        installed = blender_env(work / "profile")
        extensions = work / "extensions"
        extensions.mkdir()
        installed["BLENDER_USER_EXTENSIONS"] = str(extensions)

        def run(env, *command):
            subprocess.run([*base, *command], cwd=work, env=env, check=True)

        run(installed, "--command", "extension", "validate", archive)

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
        for folder in ("card2strand", "tests"):
            shutil.copytree(ROOT / folder, work / folder, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for suite in suites:
        with report.step(suite.name):
            run(env, *python_flags, "-P", work / "tests" / suite.name)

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
    parser.add_argument("--blender", type=Path, metavar="PATH", help="Blender executable (default: search PATH)")
    parser.add_argument("--core-only", action="store_true", help="Skip all Blender steps")
    parser.add_argument("--expected-version", metavar="X.Y.Z", help="Require this exact package version")
    parser.add_argument("--skip-install-smoke", action="store_true", help="Skip install and native reload")
    parser.add_argument("--with-demo", action="store_true", help="Also build and render the demo in isolation")
    parser.add_argument("--dist-dir", type=Path, default=ROOT / "dist", metavar="PATH")
    args = parser.parse_args()
    report = Report()
    success = False
    try:
        with report.step("Version sync"):
            version = check_versions(args.expected_version)
        with report.step("Python syntax"):
            check_syntax()
        with report.step("Core unit tests"):
            subprocess.run(
                [sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests", "-p", "test_core_*.py"],
                cwd=ROOT, check=True,
            )
        with report.step("ZIP layouts and SHA-256"):
            archive = package(args.dist_dir.expanduser().resolve(), version)
        if not args.core_only:
            with tempfile.TemporaryDirectory(prefix="card2strand-") as tmp:
                blender_checks(args, archive, report, Path(tmp))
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
