"""
test_split_utils.py
Verify deterministic split selection and filesystem materialization behavior.

Exercises the shared utility contract without downloading the Argoverse 2
dataset.

@author: Devin
"""

# Ruff import sorting combines same-module imports, while this project's Python
# style requires each imported symbol to remain on a separate line.
# ruff: noqa: I001

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path


# ==============================================================================
# Repository Imports
# ==============================================================================

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from utils import split_utils


# ==============================================================================
# Split Utility Tests
# ==============================================================================


class SplitUtilsTests(unittest.TestCase):
    """Validate deterministic and storage-safe split utility behavior."""

    def test_nested_subsets_are_deterministic_and_ceil_rounded(self) -> None:
        """Verify stable ordering, nested membership, and ceil-rounded sizes."""

        scenario_ids = [f"scenario-{index:03d}" for index in range(101)]

        first = split_utils.nested_subsets(scenario_ids, split="train", seed=2024)
        second = split_utils.nested_subsets(
            reversed(scenario_ids), split="train", seed=2024
        )

        self.assertEqual(first, second)
        self.assertEqual(len(first["05_percent"]), 6)
        self.assertEqual(len(first["10_percent"]), 11)
        self.assertTrue(set(first["05_percent"]).issubset(first["10_percent"]))

    def test_seed_changes_selection(self) -> None:
        """Verify that changing the experiment seed changes the selection."""

        scenario_ids = [f"scenario-{index:03d}" for index in range(100)]
        first = split_utils.nested_subsets(scenario_ids, split="train", seed=1)
        second = split_utils.nested_subsets(scenario_ids, split="train", seed=2)
        self.assertNotEqual(first["10_percent"], second["10_percent"])

    def test_tar_member_parser_rejects_traversal(self) -> None:
        """Verify split filtering and rejection of parent-path traversal."""

        self.assertEqual(
            split_utils.scenario_id_from_tar_member(
                "train/scenario-1/file.parquet", "train"
            ),
            "scenario-1",
        )
        self.assertIsNone(
            split_utils.scenario_id_from_tar_member(
                "val/scenario-1/file.parquet", "train"
            )
        )
        with self.assertRaises(ValueError):
            split_utils.scenario_id_from_tar_member("train/../etc/passwd", "train")

    def test_hardlink_materialization_and_manifest_round_trip(self) -> None:
        """Verify tree materialization and manifest serialization."""

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source = root / "source"
            destination = root / "destination"
            source.mkdir()
            (source / "scenario.json").write_text("{}", encoding="utf-8")

            method = split_utils.link_or_copy_tree(source, destination)
            self.assertIn(method, {"hardlink", "copy"})
            self.assertEqual(
                (destination / "scenario.json").read_text(encoding="utf-8"), "{}"
            )

            manifest = root / "train.txt"
            split_utils.write_manifest(manifest, ["a", "b"])
            self.assertEqual(split_utils.load_manifest(manifest), ("a", "b"))


# ==============================================================================
# Test Entry Point
# ==============================================================================

if __name__ == "__main__":
    unittest.main()
