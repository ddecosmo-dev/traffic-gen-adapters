"""
split_utils.py
Provide deterministic selection and manifest utilities.

Supports reproducible Argoverse 2 split generation, archive-path validation,
and manifest serialization.

@author: Devin
"""

# Ruff import sorting combines same-module imports, while this project's Python
# style requires each imported symbol to remain on a separate line.
# ruff: noqa: I001

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable
from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from pathlib import PurePosixPath


# ==============================================================================
# Subset Configuration
# ==============================================================================

SUBSET_FRACTION = 0.05
PUBLISHED_SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class SplitSpec:
    """Describe a published split and its official AV2 source.

    The published test set intentionally comes from the base Argoverse 2
    validation split, not the official Argoverse 2 test split.
    """

    source_split: str
    fraction: float
    percentage_directory: str


SPLIT_SPECS = {
    "train": SplitSpec(
        source_split="train",
        fraction=0.05,
        percentage_directory="05_percent",
    ),
    "val": SplitSpec(
        source_split="val",
        fraction=0.05,
        percentage_directory="05_percent",
    ),
    "test": SplitSpec(
        source_split="val",
        fraction=0.10,
        percentage_directory="10_percent",
    ),
}


def split_spec(split: str) -> SplitSpec:
    """Return the source and storage definition for a published split.

    Args:
        split: Published split name: ``train``, ``val``, or ``test``.

    Returns:
        Immutable split definition.

    Raises:
        ValueError: The published split name is unknown.
    """

    try:
        return SPLIT_SPECS[split]
    except KeyError as error:
        choices = ", ".join(PUBLISHED_SPLITS)
        raise ValueError(
            f"Unknown published split {split!r}; expected one of: {choices}"
        ) from error


def published_data_path(dataset_root: Path, split: str) -> Path:
    """Resolve the raw scenario directory for a published split.

    This routes train and validation to ``05_percent`` and test to
    ``10_percent``.

    Args:
        dataset_root: Root of the generated AV2 subset dataset.
        split: Published split name.

    Returns:
        Directory containing the split's scenario directories.
    """

    spec = split_spec(split)
    return dataset_root / spec.percentage_directory / split / "raw"


def published_manifest_path(dataset_root: Path, split: str) -> Path:
    """Resolve the manifest path for a published split.

    Args:
        dataset_root: Root of the generated AV2 subset dataset.
        split: Published split name.

    Returns:
        Newline-delimited manifest path for the requested split.
    """

    spec = split_spec(split)
    return (
        dataset_root
        / "manifests"
        / spec.percentage_directory
        / f"{split}.txt"
    )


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


def deterministic_subset(
    scenario_ids: Iterable[str],
    *,
    split: str,
    seed: int,
    fraction: float = SUBSET_FRACTION,
) -> list[str]:
    """Create a deterministic ceil-rounded subset.

    Args:
        scenario_ids: Scenario identifiers available in the official split.
        split: Official split name used for deterministic ranking.
        seed: Experiment seed used for deterministic ranking.
        fraction: Fraction of ranked scenarios to select.

    Returns:
        Deterministically selected scenario IDs.

    Raises:
        ValueError: No scenario IDs are provided.
        ValueError: The requested fraction is outside the interval ``(0, 1]``.
    """

    if not 0 < fraction <= 1:
        raise ValueError(f"Subset fraction must be in (0, 1], received {fraction}")

    ranked = deterministic_rank(scenario_ids, split=split, seed=seed)
    if not ranked:
        raise ValueError(f"No scenarios found for split {split!r}")

    return ranked[: math.ceil(len(ranked) * fraction)]


def deterministic_disjoint_subsets(
    scenario_ids: Iterable[str],
    *,
    split: str,
    seed: int,
    fractions: Mapping[str, float],
) -> dict[str, list[str]]:
    """Create deterministic, non-overlapping subsets from one source split.

    Subsets receive consecutive slices of a single deterministic ranking in
    mapping iteration order. This allows validation and test data to come from
    the same official split without sharing scenarios.

    Args:
        scenario_ids: Scenario identifiers available in the official split.
        split: Official split name used for deterministic ranking.
        seed: Experiment seed used for deterministic ranking.
        fractions: Output split names mapped to their source-data fractions.

    Returns:
        Output split names mapped to deterministically selected scenario IDs.

    Raises:
        ValueError: No scenario IDs or output fractions are provided.
        ValueError: A fraction is outside ``(0, 1]`` or their sum exceeds one.
        ValueError: Ceil rounding requests more scenarios than are available.
    """

    if not fractions:
        raise ValueError("At least one output fraction is required")

    invalid_fractions = {
        name: fraction
        for name, fraction in fractions.items()
        if not 0 < fraction <= 1
    }
    if invalid_fractions:
        raise ValueError(
            "Subset fractions must be in (0, 1], received "
            f"{invalid_fractions}"
        )
    if sum(fractions.values()) > 1:
        raise ValueError("The sum of disjoint subset fractions cannot exceed 1")

    ranked = deterministic_rank(scenario_ids, split=split, seed=seed)
    if not ranked:
        raise ValueError(f"No scenarios found for split {split!r}")

    subset_sizes = {
        name: math.ceil(len(ranked) * fraction)
        for name, fraction in fractions.items()
    }
    if sum(subset_sizes.values()) > len(ranked):
        raise ValueError(
            "Ceil-rounded disjoint subsets require more scenarios than are "
            f"available in split {split!r}"
        )

    subsets: dict[str, list[str]] = {}
    start = 0
    for name, size in subset_sizes.items():
        stop = start + size
        subsets[name] = ranked[start:stop]
        start = stop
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
