"""Build an installable Blender 4.2+ Extension / Legacy Add-on ZIP archive.

Usage:
    python scripts/build_extension.py
    python scripts/build_extension.py --out dist/card2strand-v1.0.0.zip
"""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PKG_DIR = ROOT / "card2strand"


def _read_manifest_version(manifest_path: Path) -> str:
    text = manifest_path.read_text(encoding="utf-8")
    m = re.search(r'^version\s*=\s*"([^"]+)"', text, flags=re.MULTILINE)
    if not m:
        raise ValueError(f"Could not find version in {manifest_path}")
    return m.group(1)


def build_zip(out_path: Path | None = None, *, extension_layout: bool = True) -> Path:
    manifest = PKG_DIR / "blender_manifest.toml"
    if not manifest.is_file():
        raise FileNotFoundError(f"Missing {manifest}")
    version = _read_manifest_version(manifest)

    if out_path is None:
        suffix = "ext" if extension_layout else "legacy"
        out_path = ROOT / "dist" / f"card2strand-{version}-{suffix}.zip"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    include_exts = {".py", ".toml"}
    written = 0
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(PKG_DIR.rglob("*")):
            if not file_path.is_file():
                continue
            if "__pycache__" in file_path.parts or file_path.suffix not in include_exts:
                continue
            rel = file_path.relative_to(PKG_DIR)
            # Blender 4.2+ Extension zip puts blender_manifest.toml at archive root (or single folder);
            # Blender 4.2+ accepts a top-level package folder containing blender_manifest.toml
            # which ALSO works cleanly for legacy Install Add-on!
            arcname = (Path("card2strand") / rel).as_posix() if not extension_layout else rel.as_posix()
            zf.write(file_path, arcname)
            written += 1

    print(f"Built {out_path} ({written} files, {out_path.stat().st_size:,} bytes)")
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
