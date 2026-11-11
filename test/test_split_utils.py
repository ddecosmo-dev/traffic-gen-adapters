"""
test_split_utils.py
Verify deterministic split selection and manifest behavior.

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

    def test_subset_is_deterministic_and_ceil_rounded(self) -> None:
        """Verify stable selection and a ceil-rounded 5% size."""

        scenario_ids = [f"scenario-{index:03d}" for index in range(101)]

        first = split_utils.deterministic_subset(
            scenario_ids,
            split="train",
            seed=2024,
        )
        second = split_utils.deterministic_subset(
            reversed(scenario_ids), split="train", seed=2024
        )

        self.assertEqual(first, second)
        self.assertEqual(len(first), 6)

    def test_seed_changes_selection(self) -> None:
        """Verify that changing the experiment seed changes the selection."""

        scenario_ids = [f"scenario-{index:03d}" for index in range(100)]
        first = split_utils.deterministic_subset(
            scenario_ids,
            split="train",
            seed=1,
        )
        second = split_utils.deterministic_subset(
            scenario_ids,
            split="train",
            seed=2,
        )
        self.assertNotEqual(first, second)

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

    def test_manifest_round_trip(self) -> None:
        """Verify manifest serialization and loading."""

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            manifest = root / "train.txt"
            split_utils.write_manifest(manifest, ["a", "b"])
            self.assertEqual(split_utils.load_manifest(manifest), ("a", "b"))


# ==============================================================================
# Test Entry Point
# ==============================================================================

if __name__ == "__main__":
    unittest.main()
