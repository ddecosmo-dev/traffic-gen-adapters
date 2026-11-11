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

    def test_published_paths_and_official_sources(self) -> None:
        """Verify each split resolves to its intended source and location."""

        dataset_root = Path("/dataset")

        self.assertEqual(split_utils.SPLIT_SPECS["train"].source_split, "train")
        self.assertEqual(split_utils.SPLIT_SPECS["val"].source_split, "val")
        self.assertEqual(split_utils.SPLIT_SPECS["test"].source_split, "val")
        self.assertEqual(
            split_utils.published_data_path(dataset_root, "train"),
            dataset_root / "05_percent" / "train" / "raw",
        )
        self.assertEqual(
            split_utils.published_data_path(dataset_root, "val"),
            dataset_root / "05_percent" / "val" / "raw",
        )
        self.assertEqual(
            split_utils.published_data_path(dataset_root, "test"),
            dataset_root / "10_percent" / "test" / "raw",
        )
        self.assertEqual(
            split_utils.published_manifest_path(dataset_root, "test"),
            dataset_root / "manifests" / "10_percent" / "test.txt",
        )

        with self.assertRaises(ValueError):
            split_utils.published_data_path(dataset_root, "official_test")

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

    def test_disjoint_subsets_use_requested_source_fractions(self) -> None:
        """Verify 5% validation and 10% test selections never overlap."""

        scenario_ids = [f"scenario-{index:03d}" for index in range(101)]

        subsets = split_utils.deterministic_disjoint_subsets(
            scenario_ids,
            split="val",
            seed=2024,
            fractions={"val": 0.05, "test": 0.10},
        )

        self.assertEqual(len(subsets["val"]), 6)
        self.assertEqual(len(subsets["test"]), 11)
        self.assertTrue(set(subsets["val"]).isdisjoint(subsets["test"]))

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
