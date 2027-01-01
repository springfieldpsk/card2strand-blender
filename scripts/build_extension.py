"""Build an installable Blender 4.2+ Extension / Legacy Add-on ZIP archive.

Usage:
    python scripts/build_extension.py
    python scripts/build_extension.py --out dist/card2strand.zip
"""
from __future__ import annotations

import argparse
import ast
import hashlib
from pathlib import Path
import re
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PKG_DIR = ROOT / "card2strand"


def read_manifest_version() -> str:
    manifest_path = PKG_DIR / "blender_manifest.toml"
    text = manifest_path.read_text(encoding="utf-8")
    try:
        import tomllib
    except ImportError:  # Keep the standalone builder usable before Python 3.11.
        match = re.search(r'^version\s*=\s*"([^"]+)"', text, flags=re.MULTILINE)
        version = match.group(1) if match else None
    else:
        version = tomllib.loads(text).get("version")
    if not isinstance(version, str) or not version or "/" in version or "\\" in version:
        raise ValueError(f"Missing or invalid version in {manifest_path}")
    return version


def read_bl_info_version() -> str:
    """Read the legacy version without executing the add-on."""
    path = PKG_DIR / "__init__.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "bl_info" for target in node.targets
        ):
            info = ast.literal_eval(node.value)
            version = info.get("version") if isinstance(info, dict) else None
            if isinstance(version, tuple) and len(version) == 3 and all(
                type(part) is int and part >= 0 for part in version
            ):
                return ".".join(map(str, version))
    raise ValueError(f"Expected a three-integer bl_info version tuple in {path}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_zip(out_path: Path | None = None, *, extension_layout: bool = True) -> Path:
    version = read_manifest_version()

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
            zf.writestr(info, path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)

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
