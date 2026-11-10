"""
dataset-split.py
Build deterministic 5% and 10% Argoverse 2 Motion Forecasting subsets.

Downloads official split archives into temporary storage, extracts only the
selected scenarios, and publishes nested datasets for adapter experiments.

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
    link_or_copy_tree,
    nested_subsets,
    scenario_id_from_tar_member,
    validate_scenario_directory,
    write_manifest,
    write_metadata,
)


# ==============================================================================
# Dataset Configuration
# ==============================================================================

OFFICIAL_SPLITS = ("train", "val", "test")
BASE_URL = "https://s3.amazonaws.com/argoverse/datasets/av2/tars/motion-forecasting"
DOWNLOAD_CHUNK_SIZE = 16 * 1024 * 1024
EXPECTED_SCENARIO_COUNTS = {
    "train": 199_908,
    "val": 24_988,
    "test": 24_984,
}

CLI_DESCRIPTION = """Build deterministic 5% and 10% Argoverse 2 Motion Forecasting subsets.

The official split archives are downloaded one at a time into a script-owned
staging directory. The tar is scanned without unpacking the full dataset; only
the selected 10% is extracted. The nested 5% subset is then hard-linked from the
10% subset when the filesystem supports it. Full archives and all staging data
are removed in ``finally`` blocks, including after failures.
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
        choices=OFFICIAL_SPLITS,
        default=list(OFFICIAL_SPLITS),
        help="Official AV2 splits to include (default: train val test).",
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


def download_with_resume(url: str, destination: Path, retries: int) -> None:
    """Download an archive and resume partial transfers when supported.

    Verifies available disk space and the final file size when the server
    advertises a content length. Failed transfers use bounded exponential
    backoff before retrying.

    Args:
        url: Archive URL to download.
        destination: Temporary path for the downloaded archive.
        retries: Maximum number of download attempts.

    Raises:
        OSError: The destination lacks enough free space.
        RuntimeError: The archive cannot be downloaded within the retry limit.
    """

    expected_size = remote_size(url)
    destination.parent.mkdir(parents=True, exist_ok=True)

    if expected_size is not None:
        existing_size = destination.stat().st_size if destination.exists() else 0
        # Reserve space for the remaining archive, selected data, and filesystem
        # overhead. Previously retained subsets are included in reported usage.
        required_free = (
            max(0, expected_size - existing_size)
            + math.ceil(expected_size * 0.10)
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
        scenario_ids: Scenario IDs selected for the 10% dataset.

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
    five_ids: list[str],
    ten_ids: list[str],
) -> str:
    """Publish the nested 10% and 5% datasets for one official split.

    The selected 10% scenarios are moved into the publish tree. The nested 5%
    scenarios are hard-linked when possible and copied otherwise.

    Args:
        publish_root: Temporary root for the completed dataset layout.
        extracted_split_root: Directory containing selected source scenarios.
        split: Official split being materialized.
        five_ids: Scenario IDs selected for the 5% dataset.
        ten_ids: Scenario IDs selected for the 10% dataset.

    Returns:
        Materialization method used for the 5% dataset.

    Raises:
        OSError: A scenario cannot be moved, linked, or copied.
        ValueError: An unsupported source entry is encountered.
    """

    ten_raw_root = publish_root / "10_percent" / split / "raw"
    five_raw_root = publish_root / "05_percent" / split / "raw"
    ten_raw_root.mkdir(parents=True, exist_ok=True)
    five_raw_root.mkdir(parents=True, exist_ok=True)

    for scenario_id in ten_ids:
        source = extracted_split_root / scenario_id
        destination = ten_raw_root / scenario_id
        shutil.move(str(source), str(destination))

    methods: set[str] = set()
    for scenario_id in five_ids:
        method = link_or_copy_tree(
            ten_raw_root / scenario_id,
            five_raw_root / scenario_id,
        )
        methods.add(method)

    write_manifest(publish_root / "manifests" / "10_percent" / f"{split}.txt", ten_ids)
    write_manifest(publish_root / "manifests" / "05_percent" / f"{split}.txt", five_ids)
    return "+".join(sorted(methods)) or "none"


def validate_published_subset(
    publish_root: Path,
    *,
    split: str,
    five_ids: list[str],
    ten_ids: list[str],
) -> None:
    """Validate nesting and scenario counts for one published split.

    Args:
        publish_root: Temporary root containing both subset datasets.
        split: Official split being validated.
        five_ids: Expected scenario IDs for the 5% dataset.
        ten_ids: Expected scenario IDs for the 10% dataset.

    Raises:
        AssertionError: The 5% selection is not contained in the 10% selection.
        RuntimeError: A published directory does not match its manifest.
    """

    if not set(five_ids).issubset(ten_ids):
        raise AssertionError(f"{split}: 5% is not nested inside 10%")

    for subset_name, expected_ids in (
        ("05_percent", five_ids),
        ("10_percent", ten_ids),
    ):
        raw_root = publish_root / subset_name / split / "raw"
        actual_ids = sorted(path.name for path in raw_root.iterdir() if path.is_dir())
        if sorted(expected_ids) != actual_ids:
            raise RuntimeError(
                f"{subset_name}/{split}: expected {len(expected_ids)} scenarios, "
                f"found {len(actual_ids)}"
            )


# ==============================================================================
# Build Orchestration
# ==============================================================================


def build_subsets(args: argparse.Namespace) -> Path:
    """Build and atomically publish all requested dataset subsets.

    Downloads one official split at a time, extracts only the selected 10%,
    validates both subset layouts, and removes the full archive immediately.
    The script-owned staging directory is removed on success and failure.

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
    metadata: dict[str, object] = {
        "dataset": "Argoverse 2 Motion Forecasting",
        "seed": args.seed,
        "selection": "SHA-256 rank with ceil-rounded 5% and 10% prefixes",
        "splits": {},
    }

    try:
        for split in args.splits:
            print(f"Building {split} subsets", flush=True)
            archive_path = staging_root / f"{split}.tar"
            extraction_root = staging_root / "extracted" / split
            url = f"{BASE_URL}/{split}.tar"
            try:
                print(f"  downloading {url}", flush=True)
                download_with_resume(url, archive_path, args.retries)
                print("  scanning scenario IDs", flush=True)
                scenario_ids = archive_scenario_ids(archive_path, split)

                expected_count = EXPECTED_SCENARIO_COUNTS[split]
                if (
                    len(scenario_ids) != expected_count
                    and not args.allow_count_mismatch
                ):
                    raise RuntimeError(
                        f"{split}: expected {expected_count} scenarios, "
                        f"archive contains {len(scenario_ids)}. Use "
                        "--allow-count-mismatch only after verifying the source."
                    )

                subsets = nested_subsets(
                    scenario_ids,
                    split=split,
                    seed=args.seed,
                )
                five_ids = subsets["05_percent"]
                ten_ids = subsets["10_percent"]
                print(
                    f"  extracting {len(ten_ids):,}/{len(scenario_ids):,} scenarios",
                    flush=True,
                )
                extracted_split_root = extract_selected(
                    archive_path,
                    extraction_root,
                    split=split,
                    scenario_ids=ten_ids,
                )
                link_method = materialize_split(
                    publish_root,
                    extracted_split_root,
                    split=split,
                    five_ids=five_ids,
                    ten_ids=ten_ids,
                )
                validate_published_subset(
                    publish_root,
                    split=split,
                    five_ids=five_ids,
                    ten_ids=ten_ids,
                )
                metadata["splits"][split] = {
                    "source_count": len(scenario_ids),
                    "05_percent_count": len(five_ids),
                    "10_percent_count": len(ten_ids),
                    "05_percent_materialization": link_method,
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
