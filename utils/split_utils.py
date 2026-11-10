"""
split_utils.py
Provide deterministic selection and subset materialization utilities.

Supports reproducible Argoverse 2 split generation, archive-path validation,
manifest serialization, and storage-efficient subset publication.

@author: Devin
"""

# Ruff import sorting combines same-module imports, while this project's Python
# style requires each imported symbol to remain on a separate line.
# ruff: noqa: I001

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
from collections.abc import Iterable
from collections.abc import Mapping
from collections.abc import Sequence
from pathlib import Path
from pathlib import PurePosixPath


# ==============================================================================
# Subset Configuration
# ==============================================================================

SUBSET_FRACTIONS = {"05_percent": 0.05, "10_percent": 0.10}


# ==============================================================================
# Deterministic Selection
# ==============================================================================


def deterministic_rank(
    scenario_ids: Iterable[str], *, split: str, seed: int
) -> list[str]:
    """Create a stable pseudo-random ordering of scenario IDs.

    Hash ranking avoids relying on directory order or the implementation details of
    ``random.shuffle``. Including the official split name prevents identical IDs in
    different splits from receiving the same rank.

    Args:
        scenario_ids: Scenario identifiers available in the official split.
        split: Official split name included in each hash input.
        seed: Experiment seed included in each hash input.

    Returns:
        Unique scenario IDs ordered by their SHA-256 rank.
    """

    unique_ids = sorted(set(scenario_ids))
    return sorted(
        unique_ids,
        key=lambda scenario_id: (
            hashlib.sha256(f"{seed}:{split}:{scenario_id}".encode()).digest(),
            scenario_id,
        ),
    )


def nested_subsets(
    scenario_ids: Iterable[str], *, split: str, seed: int
) -> dict[str, list[str]]:
    """Create ceil-rounded nested 5% and 10% subsets.

    Args:
        scenario_ids: Scenario identifiers available in the official split.
        split: Official split name used for deterministic ranking.
        seed: Experiment seed used for deterministic ranking.

    Returns:
        Mapping from subset name to its deterministically selected scenario IDs.

    Raises:
        ValueError: No scenario IDs are provided.
        AssertionError: The generated 5% subset is not contained in the 10%
        subset.
    """

    ranked = deterministic_rank(scenario_ids, split=split, seed=seed)
    if not ranked:
        raise ValueError(f"No scenarios found for split {split!r}")

    subsets = {
        name: ranked[: math.ceil(len(ranked) * fraction)]
        for name, fraction in SUBSET_FRACTIONS.items()
    }
    if not set(subsets["05_percent"]).issubset(subsets["10_percent"]):
        raise AssertionError("The 5% subset must be contained in the 10% subset")
    return subsets


# ==============================================================================
# Archive and Scenario Validation
# ==============================================================================


def scenario_id_from_tar_member(member_name: str, split: str) -> str | None:
    """Extract a scenario ID from an official archive member path.

    Args:
        member_name: Tar member path in ``<split>/<scenario_id>/...`` form.
        split: Official split name expected at the path root.

    Returns:
        The scenario ID, or ``None`` when the member does not belong to the
        requested split or does not identify a scenario.

    Raises:
        ValueError: The member path is absolute or contains parent traversal.
    """

    path = PurePosixPath(member_name)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Unsafe tar member path: {member_name!r}")
    if len(path.parts) < 2 or path.parts[0] != split:
        return None
    return path.parts[1]


def validate_scenario_directory(path: Path, scenario_id: str) -> None:
    """Verify that an AV2 scenario contains trajectory and map inputs.

    Args:
        path: Extracted scenario directory to validate.
        scenario_id: Scenario identifier used to derive the parquet filename.

    Raises:
        FileNotFoundError: The trajectory parquet or unique map archive is
        missing.
    """

    parquet_path = path / f"scenario_{scenario_id}.parquet"
    map_paths = list(path.glob("log_map_archive_*.json"))
    if not parquet_path.is_file():
        raise FileNotFoundError(f"Missing trajectory parquet: {parquet_path}")
    if len(map_paths) != 1:
        raise FileNotFoundError(
            f"Expected one map archive in {path}, found {len(map_paths)}"
        )


# ==============================================================================
# Filesystem Materialization
# ==============================================================================


def link_or_copy_tree(source: Path, destination: Path) -> str:
    """Materialize a directory tree with hard links or regular copies.

    Hard links avoid duplicate storage for the nested 5% dataset. Individual
    files fall back to copies when the filesystem does not support linking.

    Args:
        source: Source directory tree.
        destination: Destination directory tree to create.

    Returns:
        ``"hardlink"`` when all files were linked or ``"copy"`` when at least
        one file required the fallback.

    Raises:
        OSError: A destination entry cannot be linked or copied.
        ValueError: A source entry is neither a regular file nor a directory.
    """

    method = "hardlink"
    for source_path in source.rglob("*"):
        relative_path = source_path.relative_to(source)
        destination_path = destination / relative_path
        if source_path.is_dir():
            destination_path.mkdir(parents=True, exist_ok=True)
            continue
        if not source_path.is_file():
            raise ValueError(f"Unsupported source entry: {source_path}")

        destination_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(source_path, destination_path)
        except OSError:
            method = "copy"
            shutil.copy2(source_path, destination_path)
    return method


# ==============================================================================
# Manifest and Metadata Serialization
# ==============================================================================


def write_manifest(path: Path, scenario_ids: Sequence[str]) -> None:
    """Write scenario IDs to a newline-delimited manifest.

    Args:
        path: Manifest destination path.
        scenario_ids: Ordered scenario IDs to serialize.

    Raises:
        OSError: The manifest directory or file cannot be written.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(scenario_ids) + "\n", encoding="utf-8")


def load_manifest(path: Path) -> tuple[str, ...]:
    """Load and validate a newline-delimited scenario manifest.

    Args:
        path: Manifest file to load.

    Returns:
        Scenario IDs in manifest order.

    Raises:
        OSError: The manifest cannot be read.
        ValueError: The manifest contains duplicate scenario IDs.
    """

    scenario_ids = tuple(
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )
    if len(scenario_ids) != len(set(scenario_ids)):
        raise ValueError(f"Manifest contains duplicate scenario IDs: {path}")
    return scenario_ids


def write_metadata(path: Path, metadata: Mapping[str, object]) -> None:
    """Write build metadata as formatted JSON.

    Args:
        path: Metadata destination path.
        metadata: JSON-compatible build metadata.

    Raises:
        OSError: The metadata directory or file cannot be written.
        TypeError: A metadata value is not JSON serializable.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
