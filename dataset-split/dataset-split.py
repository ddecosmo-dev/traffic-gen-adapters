"""
dataset-split.py
Build deterministic Argoverse 2 Motion Forecasting experiment splits.

Downloads official split archives into temporary storage, extracts only the
selected scenarios, and publishes compact train, validation, and test data for
adapter experiments. Test scenarios come from official validation data and do
not overlap the published validation split.

@author: Devin
"""

# Ruff import sorting combines same-module imports, while this project's Python
# style requires each imported symbol to remain on a separate line.
# ruff: noqa: I001

from __future__ import annotations

import argparse
import math
import os
import shutil
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from pathlib import PurePosixPath
from urllib.error import HTTPError
from urllib.error import URLError
from urllib.request import Request
from urllib.request import urlopen


# ==============================================================================
# Repository Imports
# ==============================================================================

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from utils.split_utils import (
    PUBLISHED_SPLITS,
    SPLIT_SPECS,
    deterministic_disjoint_subsets,
    deterministic_subset,
    published_data_path,
    published_manifest_path,
    scenario_id_from_tar_member,
    validate_scenario_directory,
    write_manifest,
    write_metadata,
)


# ==============================================================================
# Dataset Configuration
# ==============================================================================

SOURCE_SPLITS = tuple(
    dict.fromkeys(spec.source_split for spec in SPLIT_SPECS.values())
)
BASE_URL = "https://s3.amazonaws.com/argoverse/datasets/av2/tars/motion-forecasting"
DOWNLOAD_CHUNK_SIZE = 16 * 1024 * 1024
EXPECTED_SCENARIO_COUNTS = {
    "train": 199_908,
    "val": 24_988,
}

CLI_DESCRIPTION = """Build deterministic Argoverse 2 Motion Forecasting splits.

The official train and validation archives are downloaded one at a time into a
script-owned staging directory. The tar is scanned without unpacking the full
dataset. The published train and validation splits contain 5% of their official
sources. The published test split contains a separate 10% of official validation
data and has no overlap with published validation. Full archives and all staging
data are removed in ``finally`` blocks, including after failures.
"""


# ==============================================================================
# Command-Line Configuration
# ==============================================================================


def parse_args() -> argparse.Namespace:
    """Parse command-line options for the subset build.

    Returns:
        Parsed command-line arguments.
    """

    parser = argparse.ArgumentParser(description=CLI_DESCRIPTION)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=REPOSITORY_ROOT / "data" / "av2-motion-forecasting",
        help="Destination. It must not already exist.",
    )
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=PUBLISHED_SPLITS,
        default=list(PUBLISHED_SPLITS),
        help="Published splits to include (default: train val test).",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=5,
        help="Download attempts per archive.",
    )
    parser.add_argument(
        "--allow-count-mismatch",
        action="store_true",
        help="Allow a source archive whose scenario count differs from AV2 v1.",
    )
    return parser.parse_args()


# ==============================================================================
# Download Helpers
# ==============================================================================


def remote_size(url: str) -> int | None:
    """Read the advertised byte size for a remote archive.

    Args:
        url: Archive URL to inspect with an HTTP HEAD request.

    Returns:
        The remote content length in bytes, or ``None`` when the server does
        not provide a usable response.
    """

    request = Request(
        url, method="HEAD", headers={"User-Agent": "av2-subset-builder/1"}
    )
    try:
        with urlopen(request, timeout=60) as response:
            value = response.headers.get("Content-Length")
            return int(value) if value is not None else None
    except (HTTPError, URLError, TimeoutError):
        return None


def download_with_resume(
    url: str,
    destination: Path,
    retries: int,
    retained_fraction: float,
) -> None:
    """Download an archive and resume partial transfers when supported.

    Verifies available disk space and the final file size when the server
    advertises a content length. Failed transfers use bounded exponential
    backoff before retrying.

    Args:
        url: Archive URL to download.
        destination: Temporary path for the downloaded archive.
        retries: Maximum number of download attempts.
        retained_fraction: Fraction of the archive expected to be extracted.

    Raises:
        OSError: The destination lacks enough free space.
        RuntimeError: The archive cannot be downloaded within the retry limit.
    """

    expected_size = remote_size(url)
    destination.parent.mkdir(parents=True, exist_ok=True)

    if expected_size is not None:
        existing_size = destination.stat().st_size if destination.exists() else 0
        # Reserve space for the remaining archive, the selected data, and
        # filesystem overhead. Retained splits are included in reported usage.
        required_free = (
            max(0, expected_size - existing_size)
            + math.ceil(expected_size * retained_fraction)
            + 1024**3
        )
        available_free = shutil.disk_usage(destination.parent).free
        if available_free < required_free:
            raise OSError(
                f"Insufficient free space in {destination.parent}: "
                f"need about {required_free / 1e9:.1f} GB, "
                f"have {available_free / 1e9:.1f} GB"
            )

    for attempt in range(1, retries + 1):
        existing_size = destination.stat().st_size if destination.exists() else 0
        if expected_size is not None and existing_size == expected_size:
            return

        headers = {"User-Agent": "av2-subset-builder/1"}
        if existing_size:
            headers["Range"] = f"bytes={existing_size}-"

        try:
            request = Request(url, headers=headers)
            with urlopen(request, timeout=120) as response:
                status = getattr(response, "status", response.getcode())
                if existing_size and status != 206:
                    # Restart when Range is ignored to avoid appending duplicate bytes.
                    destination.unlink(missing_ok=True)
                    existing_size = 0
                mode = "ab" if existing_size and status == 206 else "wb"
                downloaded = existing_size
                last_report = time.monotonic()
                with destination.open(mode) as archive:
                    while True:
                        chunk = response.read(DOWNLOAD_CHUNK_SIZE)
                        if not chunk:
                            break
                        archive.write(chunk)
                        downloaded += len(chunk)
                        now = time.monotonic()
                        if now - last_report >= 10:
                            if expected_size:
                                percentage = 100 * downloaded / expected_size
                                print(
                                    f"  downloaded {downloaded / 1e9:.2f} GB "
                                    f"of {expected_size / 1e9:.2f} GB "
                                    f"({percentage:.1f}%)",
                                    flush=True,
                                )
                            else:
                                print(
                                    f"  downloaded {downloaded / 1e9:.2f} GB",
                                    flush=True,
                                )
                            last_report = now

            actual_size = destination.stat().st_size
            if expected_size is not None and actual_size != expected_size:
                raise OSError(
                    f"Size mismatch for {destination}: "
                    f"expected {expected_size}, got {actual_size}"
                )
            return
        except (HTTPError, URLError, TimeoutError, OSError) as error:
            if attempt == retries:
                raise RuntimeError(
                    f"Failed to download {url} after {retries} attempts"
                ) from error
            delay = min(2 ** (attempt - 1), 30)
            print(
                f"  attempt {attempt} failed ({error}); retrying in {delay}s",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(delay)


# ==============================================================================
# Archive Inspection and Extraction
# ==============================================================================


def archive_scenario_ids(archive_path: Path, split: str) -> list[str]:
    """Collect scenario IDs from an official split archive.

    Args:
        archive_path: Local path to the uncompressed tar archive.
        split: Official split name expected at the archive root.

    Returns:
        Sorted unique scenario IDs found in the archive.

    Raises:
        ValueError: A tar member contains an unsafe path.
        tarfile.TarError: The archive cannot be read.
    """

    scenario_ids: set[str] = set()
    with tarfile.open(archive_path, mode="r:") as archive:
        for member in archive:
            scenario_id = scenario_id_from_tar_member(member.name, split)
            if scenario_id:
                scenario_ids.add(scenario_id)
    return sorted(scenario_ids)


def is_safe_selected_member(
    member: tarfile.TarInfo, *, split: str, selected_ids: set[str]
) -> bool:
    """Determine whether a tar member is safe and belongs to the selection.

    Args:
        member: Tar member under review.
        split: Official split name expected at the archive root.
        selected_ids: Scenario IDs selected for extraction.

    Returns:
        ``True`` when the member belongs to a selected scenario; otherwise,
        ``False``.

    Raises:
        ValueError: The member path or member type is unsafe to extract.
    """

    scenario_id = scenario_id_from_tar_member(member.name, split)
    if scenario_id not in selected_ids:
        return False
    path = PurePosixPath(member.name)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Unsafe tar member: {member.name!r}")
    if not (member.isdir() or member.isfile()):
        raise ValueError(f"Unsupported tar member type: {member.name!r}")
    return True


def extract_selected(
    archive_path: Path,
    extraction_root: Path,
    *,
    split: str,
    scenario_ids: list[str],
) -> Path:
    """Extract and validate only the selected scenarios from an archive.

    Args:
        archive_path: Local path to the official split archive.
        extraction_root: Temporary directory that receives extracted members.
        split: Official split name expected at the archive root.
        scenario_ids: Scenario IDs selected for the published dataset.

    Returns:
        Directory containing the extracted scenarios for ``split``.

    Raises:
        FileNotFoundError: A scenario lacks its trajectory or map input.
        RuntimeError: Selected scenarios or archive files are missing.
        ValueError: An unsafe tar member is encountered.
        tarfile.TarError: The archive cannot be read or extracted.
    """

    selected_ids = set(scenario_ids)
    extraction_root.mkdir(parents=True, exist_ok=True)
    extracted_files = 0

    with tarfile.open(archive_path, mode="r:") as archive:
        for member in archive:
            if not is_safe_selected_member(
                member, split=split, selected_ids=selected_ids
            ):
                continue
            archive.extract(member, path=extraction_root, filter="data")
            if member.isfile():
                extracted_files += 1

    split_root = extraction_root / split
    found_ids = {path.name for path in split_root.iterdir() if path.is_dir()}
    missing_ids = selected_ids - found_ids
    if missing_ids:
        preview = ", ".join(sorted(missing_ids)[:5])
        raise RuntimeError(
            f"Archive extraction missed {len(missing_ids)} {split} scenarios: {preview}"
        )
    if extracted_files == 0:
        raise RuntimeError(f"No files were extracted from {archive_path}")

    for scenario_id in scenario_ids:
        validate_scenario_directory(split_root / scenario_id, scenario_id)
    return split_root


# ==============================================================================
# Subset Materialization and Validation
# ==============================================================================


def materialize_split(
    publish_root: Path,
    extracted_split_root: Path,
    *,
    split: str,
    scenario_ids: list[str],
) -> None:
    """Publish one selected dataset split.

    Selected scenarios are moved from extraction scratch into the completed
    publish tree.

    Args:
        publish_root: Temporary root for the completed dataset layout.
        extracted_split_root: Directory containing selected source scenarios.
        split: Output split being materialized.
        scenario_ids: Scenario IDs selected for the output split.

    Raises:
        OSError: A scenario cannot be moved into the publish tree.
    """

    raw_root = published_data_path(publish_root, split)
    raw_root.mkdir(parents=True, exist_ok=True)

    for scenario_id in scenario_ids:
        source = extracted_split_root / scenario_id
        destination = raw_root / scenario_id
        shutil.move(str(source), str(destination))

    write_manifest(
        published_manifest_path(publish_root, split),
        scenario_ids,
    )


def validate_published_subset(
    publish_root: Path,
    *,
    split: str,
    scenario_ids: list[str],
) -> None:
    """Validate scenario membership for one published split.

    Args:
        publish_root: Temporary root containing the selected dataset.
        split: Published split being validated.
        scenario_ids: Expected scenario IDs for the published split.

    Raises:
        RuntimeError: A published directory does not match its manifest.
    """

    raw_root = published_data_path(publish_root, split)
    actual_ids = sorted(path.name for path in raw_root.iterdir() if path.is_dir())
    if sorted(scenario_ids) != actual_ids:
        raise RuntimeError(
            f"{raw_root.relative_to(publish_root)}: expected "
            f"{len(scenario_ids)} scenarios, "
            f"found {len(actual_ids)}"
        )


# ==============================================================================
# Build Orchestration
# ==============================================================================


def build_subsets(args: argparse.Namespace) -> Path:
    """Build and atomically publish all requested dataset subsets.

    Downloads one required official source split at a time, extracts only the
    selected scenarios, validates the published layout, and removes the full
    archive immediately. The script-owned staging directory is removed on
    success and failure.

    Args:
        args: Parsed command-line configuration for the build.

    Returns:
        Final output root containing the published subsets and manifests.

    Raises:
        FileExistsError: The requested output root already exists.
        OSError: Download, extraction, or publication fails.
        RuntimeError: Source counts or published contents fail validation.
        ValueError: Source data contains an unsafe or invalid entry.
        tarfile.TarError: A source archive cannot be processed.
    """

    output_root = args.output_root.expanduser().resolve()
    if output_root.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing output: {output_root}. "
            "Move or remove it explicitly before rebuilding."
        )

    output_root.parent.mkdir(parents=True, exist_ok=True)
    staging_root = Path(
        tempfile.mkdtemp(prefix=".av2-subset-build-", dir=output_root.parent)
    )
    publish_root = staging_root / "publish"
    publish_root.mkdir()
    split_metadata: dict[str, object] = {}
    metadata: dict[str, object] = {
        "dataset": "Argoverse 2 Motion Forecasting",
        "seed": args.seed,
        "selection": (
            "SHA-256 rank with ceil-rounded subsets: 5% of official train; "
            "first 5% of official val for validation; next disjoint 10% of "
            "official val for test"
        ),
        "splits": split_metadata,
    }
    requested_splits = set(args.splits)

    try:
        for source_split in SOURCE_SPLITS:
            output_splits = [
                split
                for split in PUBLISHED_SPLITS
                if split in requested_splits
                and SPLIT_SPECS[split].source_split == source_split
            ]
            if not output_splits:
                continue

            output_names = ", ".join(output_splits)
            print(
                f"Building {output_names} from official {source_split}",
                flush=True,
            )
            archive_path = staging_root / f"{source_split}.tar"
            extraction_root = staging_root / "extracted" / source_split
            url = f"{BASE_URL}/{source_split}.tar"
            retained_fraction = sum(
                SPLIT_SPECS[split].fraction
                for split in output_splits
            )
            try:
                print(f"  downloading {url}", flush=True)
                download_with_resume(
                    url,
                    archive_path,
                    args.retries,
                    retained_fraction,
                )
                print("  scanning scenario IDs", flush=True)
                scenario_ids = archive_scenario_ids(archive_path, source_split)

                expected_count = EXPECTED_SCENARIO_COUNTS[source_split]
                if (
                    len(scenario_ids) != expected_count
                    and not args.allow_count_mismatch
                ):
                    raise RuntimeError(
                        f"{source_split}: expected {expected_count} scenarios, "
                        f"archive contains {len(scenario_ids)}. Use "
                        "--allow-count-mismatch only after verifying the source."
                    )

                if source_split == "train":
                    selected_by_split = {
                        "train": deterministic_subset(
                            scenario_ids,
                            split=source_split,
                            seed=args.seed,
                            fraction=SPLIT_SPECS["train"].fraction,
                        )
                    }
                else:
                    # Always reserve validation's first 5% when selecting test,
                    # even if only test was requested. This keeps test stable and
                    # disjoint from the canonical published validation split.
                    selected_by_split = deterministic_disjoint_subsets(
                        scenario_ids,
                        split=source_split,
                        seed=args.seed,
                        fractions={
                            split: SPLIT_SPECS[split].fraction
                            for split in ("val", "test")
                        },
                    )

                selected_ids = [
                    scenario_id
                    for split in output_splits
                    for scenario_id in selected_by_split[split]
                ]
                print(
                    f"  extracting {len(selected_ids):,}/{len(scenario_ids):,} "
                    "scenarios",
                    flush=True,
                )
                extracted_split_root = extract_selected(
                    archive_path,
                    extraction_root,
                    split=source_split,
                    scenario_ids=selected_ids,
                )

                for split in output_splits:
                    spec = SPLIT_SPECS[split]
                    split_ids = selected_by_split[split]
                    materialize_split(
                        publish_root,
                        extracted_split_root,
                        split=split,
                        scenario_ids=split_ids,
                    )
                    validate_published_subset(
                        publish_root,
                        split=split,
                        scenario_ids=split_ids,
                    )
                    split_metadata[split] = {
                        "source_split": source_split,
                        "source_count": len(scenario_ids),
                        "fraction": spec.fraction,
                        "selected_count": len(split_ids),
                        "source_url": url,
                    }
            finally:
                # Never retain the full archive or per-split extraction scratch.
                archive_path.unlink(missing_ok=True)
                shutil.rmtree(extraction_root, ignore_errors=True)

        write_metadata(publish_root / "metadata.json", metadata)
        os.replace(publish_root, output_root)
        print(f"Published subsets to {output_root}", flush=True)
        return output_root
    finally:
        # Restrict final cleanup to the unique directory created by this process.
        shutil.rmtree(staging_root, ignore_errors=True)


def main() -> int:
    """Run the subset builder command-line workflow.

    Returns:
        Process exit code: zero on success and one for handled build failures.
    """

    args = parse_args()
    try:
        build_subsets(args)
    except (
        FileExistsError,
        RuntimeError,
        OSError,
        ValueError,
        tarfile.TarError,
    ) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


# ==============================================================================
# Script Entry Point
# ==============================================================================

if __name__ == "__main__":
    raise SystemExit(main())
