"""Build an installable Blender 4.2+ Extension / Legacy Add-on ZIP archive.

Usage:
    python scripts/build_extension.py
    python scripts/build_extension.py --out dist/card2strand.zip
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PKG_DIR = ROOT / "card2strand"
MANIFEST_META_FIELDS = ("version", "name", "tagline", "maintainer", "blender_version_min")


def read_manifest_meta() -> dict[str, str]:
    """Read required metadata fields from card2strand/blender_manifest.toml."""
    manifest_path = PKG_DIR / "blender_manifest.toml"
    text = manifest_path.read_text(encoding="utf-8")
    try:
        import tomllib
    except ImportError:  # Keep the standalone builder usable before Python 3.11.
        data: dict[str, object] = {}
        for field in MANIFEST_META_FIELDS:
            match = re.search(rf'^{field}\s*=\s*"([^"]+)"', text, flags=re.MULTILINE)
            if match:
                data[field] = match.group(1)
    else:
        data = tomllib.loads(text)

    meta: dict[str, str] = {}
    for field in MANIFEST_META_FIELDS:
        value = data.get(field)
        if not isinstance(value, str) or not value:
            raise ValueError(f"Missing or invalid {field!r} in {manifest_path}")
        meta[field] = value

    version = meta["version"]
    if "/" in version or "\\" in version:
        raise ValueError(f"Invalid version in {manifest_path}: {version!r}")
    return meta


def read_manifest_version() -> str:
    return read_manifest_meta()["version"]


def read_pyproject_version() -> str:
    """Read [project].version from pyproject.toml."""
    pyproject_path = ROOT / "pyproject.toml"
    text = pyproject_path.read_text(encoding="utf-8")
    version: object = None
    try:
        import tomllib
    except ImportError:  # Keep the standalone builder usable before Python 3.11.
        section = re.search(r"(?ms)^\[project\]\s*\n(.*?)(?=^\[|\Z)", text)
        if section:
            match = re.search(r'^version\s*=\s*"([^"]+)"', section.group(1), flags=re.MULTILINE)
            if match:
                version = match.group(1)
    else:
        project = tomllib.loads(text).get("project")
        if isinstance(project, dict):
            version = project.get("version")

    if not isinstance(version, str) or not version:
        raise ValueError(f"Missing or invalid [project].version in {pyproject_path}")
    return version


def _is_bl_info_node(node: ast.stmt) -> bool:
    if isinstance(node, ast.Assign):
        return any(isinstance(target, ast.Name) and target.id == "bl_info" for target in node.targets)
    if isinstance(node, ast.AnnAssign):
        return isinstance(node.target, ast.Name) and node.target.id == "bl_info"
    return False


def has_bl_info(source_text: str, filename: str = "<string>") -> bool:
    """Return True if the module defines a top-level bl_info assignment."""
    tree = ast.parse(source_text, filename=filename)
    return any(_is_bl_info_node(node) for node in tree.body)


def extract_bl_info_version(text: str, filename: str = "<string>") -> str:
    """Extract the three-integer bl_info['version'] tuple from Python source text."""
    tree = ast.parse(text, filename=filename)
    for node in tree.body:
        if (
            isinstance(node, (ast.Assign, ast.AnnAssign))
            and _is_bl_info_node(node)
            and node.value is not None
        ):
            info = ast.literal_eval(node.value)
            version = info.get("version") if isinstance(info, dict) else None
            if isinstance(version, tuple) and len(version) == 3 and all(
                type(part) is int and part >= 0 for part in version
            ):
                return ".".join(map(str, version))
    raise ValueError(f"Expected a three-integer bl_info version tuple in {filename}")


def read_bl_info_version(source_text: str | None = None) -> str:
    """Read the legacy bl_info version without executing the add-on."""
    if source_text is not None:
        return extract_bl_info_version(source_text)
    path = PKG_DIR / "__init__.py"
    return extract_bl_info_version(path.read_text(encoding="utf-8"), filename=str(path))


def _parse_version_tuple(value: str, field: str) -> tuple[int, int, int]:
    parts = value.split(".")
    if len(parts) != 3 or not all(part.isdigit() for part in parts):
        raise ValueError(f"Expected X.Y.Z for {field}, got {value!r}")
    return int(parts[0]), int(parts[1]), int(parts[2])


def render_legacy_bl_info(meta: dict[str, str]) -> str:
    """Synthesize a clean bl_info block derived from blender_manifest.toml."""
    info: dict[str, str | tuple[int, int, int]] = {
        "name": meta["name"],
        "author": meta["maintainer"],
        "version": _parse_version_tuple(meta["version"], "version"),
        "blender": _parse_version_tuple(meta["blender_version_min"], "blender_version_min"),
        "location": "View3D > Sidebar > Card2Strand",
        "description": meta["tagline"],
        "category": "Object",
    }
    lines = ["bl_info = {"]
    for key, val in info.items():
        rendered = repr(val) if isinstance(val, tuple) else json.dumps(val)
        lines.append(f'    "{key}": {rendered},')
    lines.append("}")
    return "\n".join(lines)


def inject_legacy_bl_info(init_source: str, meta: dict[str, str]) -> str:
    """Return __init__.py source with synthesized bl_info for legacy add-on ZIPs."""
    if has_bl_info(init_source, filename="card2strand/__init__.py"):
        raise ValueError("Source __init__.py must not already define bl_info")
    normalized = init_source.replace("\r\n", "\n")
    block = (
        "# Synthesized for legacy scripts/addons/ installation.\n"
        + render_legacy_bl_info(meta)
        + "\n\n\n"
    )
    anchor = "def register() -> None:"
    idx = normalized.find(anchor)
    if idx != -1:
        return normalized[:idx] + block + normalized[idx:]
    return normalized.rstrip("\n") + "\n\n" + block


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_zip(out_path: Path | None = None, *, extension_layout: bool = True) -> Path:
    meta = read_manifest_meta()
    version = meta["version"]

    if out_path is None:
        suffix = "ext" if extension_layout else "legacy"
        out_path = ROOT / "dist" / f"card2strand-{version}-{suffix}.zip"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    files = {name: ROOT / name for name in ("LICENSE", "README.md")}
    if extension_layout:
        files["blender_manifest.toml"] = PKG_DIR / "blender_manifest.toml"
    for path in PKG_DIR.rglob("*.py"):
        rel = path.relative_to(PKG_DIR)
        if (
            not path.is_file()
            or path.is_symlink()
            or path.name.startswith("test_")
            or any(p.startswith(".") or p in {"__pycache__", "tests"} for p in rel.parts)
            or not (path.parent / "__init__.py").is_file()
        ):
            continue
        files[rel.as_posix()] = path

    prefix = "" if extension_layout else "card2strand/"
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, path in sorted(files.items()):
            # Fixed timestamp and Unix permissions keep checkout metadata out of hashes.
            info = zipfile.ZipInfo(prefix + name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            if not extension_layout and name == "__init__.py":
                source = path.read_text(encoding="utf-8")
                payload = inject_legacy_bl_info(source, meta).encode("utf-8")
            else:
                payload = path.read_bytes()
            zf.writestr(info, payload, compress_type=zipfile.ZIP_DEFLATED)

    print(f"Built {out_path} ({len(files)} files, {out_path.stat().st_size:,} bytes)")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--legacy",
        action="store_true",
        help="Wrap files inside a top-level card2strand/ folder for legacy scripts/addons/ install.",
    )
    args = parser.parse_args()
    build_zip(args.out, extension_layout=not args.legacy)


if __name__ == "__main__":
    main()
