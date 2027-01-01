"""Blender-free packaging, manifest store compliance, and i18n unit tests."""
from __future__ import annotations

import ast
from pathlib import Path
import string
import sys
import tempfile
import unittest
import zipfile

import tomllib

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import build_extension

from card2strand.translations import TRANSLATIONS


def _extract_placeholders(text: str) -> list[str]:
    """Return sorted Python str.format placeholder field names from text."""
    fields: list[str] = []
    for _, field_name, _, _ in string.Formatter().parse(text):
        if field_name is not None:
            fields.append(field_name)
    return sorted(fields)


def _find_duplicate_dict_keys(source_path: Path) -> list[tuple[int, object]]:
    """Detect duplicate literal keys in any dict expression in a Python module."""
    tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
    duplicates: list[tuple[int, object]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Dict):
            continue
        seen: set[object] = set()
        for key in node.keys:
            if key is None:  # **unpacking
                continue
            try:
                value = ast.literal_eval(key)
            except (ValueError, TypeError):
                continue
            if value in seen:
                duplicates.append((key.lineno, value))
            else:
                seen.add(value)
    return duplicates


class TestManifestAndInitCompliance(unittest.TestCase):
    def test_blender_manifest_store_compliance(self) -> None:
        manifest_path = ROOT / "card2strand" / "blender_manifest.toml"
        data = tomllib.loads(manifest_path.read_text(encoding="utf-8"))

        self.assertEqual(data.get("schema_version"), "1.0.0")
        self.assertEqual(data.get("id"), "card2strand")

        version = data.get("version")
        self.assertIsInstance(version, str)
        parts = version.split(".")
        self.assertEqual(len(parts), 3)
        self.assertTrue(all(p.isdigit() for p in parts))

        tagline = data.get("tagline")
        self.assertIsInstance(tagline, str)
        self.assertTrue(0 < len(tagline) <= 64, f"tagline too long: {len(tagline)}")
        self.assertFalse(tagline.endswith("."), "tagline must not end with a period")

        perms = data.get("permissions")
        self.assertIsInstance(perms, dict)
        files_perm = perms.get("files")
        self.assertIsInstance(files_perm, str)
        self.assertTrue(0 < len(files_perm) <= 64, f"permissions.files too long: {len(files_perm)}")
        self.assertFalse(files_perm.endswith("."), "permissions.files must not end with a period")

        self.assertEqual(data.get("license"), ["SPDX:GPL-3.0-or-later"])

        copyright_entries = data.get("copyright")
        self.assertIsInstance(copyright_entries, list)
        self.assertGreater(len(copyright_entries), 0)
        self.assertTrue(all(isinstance(item, str) and item.strip() for item in copyright_entries))

        self.assertIsInstance(data.get("build"), dict)

    def test_source_init_has_no_legacy_bl_info(self) -> None:
        init_path = ROOT / "card2strand" / "__init__.py"
        source = init_path.read_text(encoding="utf-8")
        self.assertFalse(build_extension.has_bl_info(source, filename=str(init_path)))

    def test_pyproject_version_matches_manifest(self) -> None:
        pyproject_path = ROOT / "pyproject.toml"
        self.assertTrue(pyproject_path.is_file(), "pyproject.toml must exist")
        self.assertEqual(
            build_extension.read_pyproject_version(),
            build_extension.read_manifest_version(),
        )


class TestBuildExtensionRoundTrip(unittest.TestCase):
    def test_extension_zip_contents_and_deterministic_sha256(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            out1 = tmp / "ext1.zip"
            out2 = tmp / "ext2.zip"
            build_extension.build_zip(out1, extension_layout=True)
            build_extension.build_zip(out2, extension_layout=True)

            self.assertEqual(
                build_extension.sha256_file(out1),
                build_extension.sha256_file(out2),
            )

            with zipfile.ZipFile(out1, "r") as zf:
                names = zf.namelist()
                self.assertIn("blender_manifest.toml", names)
                self.assertIn("__init__.py", names)
                self.assertIn("LICENSE", names)
                self.assertIn("README.md", names)
                self.assertFalse(any("__pycache__" in n for n in names))
                self.assertFalse(any(Path(n).name.startswith("test_") for n in names))

                init_src = zf.read("__init__.py").decode("utf-8")
                self.assertFalse(build_extension.has_bl_info(init_src, filename="ext:__init__.py"))

    def test_legacy_zip_layout_and_synthesized_bl_info(self) -> None:
        manifest_version = build_extension.read_manifest_version()
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir) / "legacy.zip"
            build_extension.build_zip(out, extension_layout=False)

            with zipfile.ZipFile(out, "r") as zf:
                names = zf.namelist()
                self.assertTrue(all(n.startswith("card2strand/") for n in names))
                self.assertNotIn("blender_manifest.toml", names)
                self.assertNotIn("card2strand/blender_manifest.toml", names)
                self.assertIn("card2strand/__init__.py", names)
                self.assertFalse(any("__pycache__" in n for n in names))
                self.assertFalse(any(Path(n).name.startswith("test_") for n in names))

                init_src = zf.read("card2strand/__init__.py").decode("utf-8")
                self.assertTrue(build_extension.has_bl_info(init_src, filename="legacy:__init__.py"))
                self.assertEqual(
                    build_extension.extract_bl_info_version(init_src, filename="legacy:__init__.py"),
                    manifest_version,
                )


class TestTranslations(unittest.TestCase):
    def test_zh_hans_entries_non_empty_and_placeholders_preserved(self) -> None:
        self.assertIn("zh_HANS", TRANSLATIONS)
        table = TRANSLATIONS["zh_HANS"]
        self.assertGreater(len(table), 0)

        for key, value in table.items():
            with self.subTest(key=key):
                self.assertIsInstance(key, tuple)
                self.assertEqual(len(key), 2)
                self.assertIsInstance(value, str)
                self.assertTrue(value.strip(), f"Empty translation for {key!r}")
                src_text = key[1]
                self.assertEqual(
                    _extract_placeholders(src_text),
                    _extract_placeholders(value),
                    f"Format placeholder mismatch for {key!r} -> {value!r}",
                )

    def test_translations_source_has_no_duplicate_keys(self) -> None:
        path = ROOT / "card2strand" / "translations.py"
        duplicates = _find_duplicate_dict_keys(path)
        self.assertEqual(duplicates, [], f"Duplicate keys found in translations.py: {duplicates}")


if __name__ == "__main__":
    unittest.main()
