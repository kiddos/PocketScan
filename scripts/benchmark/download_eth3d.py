#!/usr/bin/env python3
"""Download ETH3D datasets into PocketScan's `data/eth3d/` directory.

Supports two ETH3D tracks:
  1. `slam` (default): Sequential RGB-D / monocular / stereo SLAM sequences
     (`https://www.eth3d.net/data/slam/datasets/<scene>_<modality>.zip`).
  2. `mvs`: High-resolution DSLR Multi-View Stereo training scenes with
     millimeter-accurate laser-scanner ground truth
     (`https://www.eth3d.net/data/<scene>_<asset>.7z`).

No token or registration is required (CC BY-NC-SA 4.0).

Examples:
  # Preview planned downloads without hitting the network:
  uv run python scripts/benchmark/download_eth3d.py \
      --mode slam --scenes table_3 plant_1 --modalities rgbd --dry-run

  # Download ETH3D SLAM RGB-D sequences and extract them:
  uv run python scripts/benchmark/download_eth3d.py \
      --mode slam --scenes table_3 plant_1 --modalities rgbd --extract

  # Download ETH3D high-res MVS DSLR images + laser-scan ground truth:
  uv run python scripts/benchmark/download_eth3d.py \
      --mode mvs --scenes office pipes --assets dslr_undistorted dslr_scan_eval --extract
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    tqdm = None

DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[2] / "data" / "eth3d"
SLAM_BASE_URL = "https://www.eth3d.net/data/slam/datasets"
SLAM_CALIB_BASE_URL = "https://www.eth3d.net/data/slam/calibration"
MVS_BASE_URL = "https://www.eth3d.net/data"
CHUNK_SIZE = 1024 * 1024  # 1 MiB

SLAM_MODALITIES = ("rgbd", "mono", "stereo", "imu", "raw")
MVS_ASSETS = (
    "dslr_undistorted",
    "dslr_jpg",
    "dslr_scan_eval",
    "scan_clean",
    "scan_raw",
    "dslr_depth",
    "dslr_occlusion",
)

# Commonly used ETH3D indoor MVS training scenes (laser-scanned GT).
DEFAULT_MVS_SCENES = (
    "delivery_area",
    "electro",
    "kicker",
    "office",
    "pipes",
    "relief",
    "relief_2",
    "terrains",
)

# Commonly used ETH3D SLAM indoor sequences.
DEFAULT_SLAM_SCENES = (
    "table_3",
    "plant_1",
)


def extract_archive(archive_path: Path, dest_dir: Path) -> bool:
    """Extract a .zip or .7z archive into dest_dir."""
    suffix = archive_path.suffix.lower()
    if suffix == ".zip":
        try:
            with zipfile.ZipFile(archive_path, "r") as zf:
                zf.extractall(dest_dir)
            print(f"[unzip] extracted {archive_path} -> {dest_dir}")
            return True
        except zipfile.BadZipFile:
            print(f"[error] Corrupt zip archive: {archive_path}", file=sys.stderr)
            return False

    if suffix == ".7z":
        seven_zip = shutil.which("7z") or shutil.which("7za") or shutil.which("7zz")
        if not seven_zip:
            print(
                f"[warn] 7z not found in PATH; skipping extraction of {archive_path}. "
                f"Install p7zip-full (e.g. `sudo apt install p7zip-full`) to extract .7z files.",
                file=sys.stderr,
            )
            return False
        dest_dir.mkdir(parents=True, exist_ok=True)
        res = subprocess.run(
            [seven_zip, "x", "-y", f"-o{dest_dir}", str(archive_path)],
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            print(
                f"[error] 7z extraction failed for {archive_path}: {res.stderr.strip()}",
                file=sys.stderr,
            )
            return False
        print(f"[7z] extracted {archive_path} -> {dest_dir}")
        return True

    return True


def download_file(
    url: str,
    dest_path: Path,
    *,
    force: bool = False,
    dry_run: bool = False,
    extract: bool = False,
    extract_dir: Path | None = None,
) -> bool:
    """Download a single file atomically. Returns True on success, False on failure."""
    if dest_path.exists() and not force:
        print(f"[skip] {dest_path} (already exists)")
        if extract and not dry_run:
            return extract_archive(dest_path, extract_dir or dest_path.parent)
        return True

    if dry_run:
        print(f"[dry-run] {url} -> {dest_path}")
        return True

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_suffix(dest_path.suffix + ".part")

    req = urllib.request.Request(url, headers={"User-Agent": "PocketScan-Downloader/1.0"})
    try:
        with urllib.request.urlopen(req) as resp:
            total = resp.headers.get("Content-Length")
            total_bytes = int(total) if total and total.isdigit() else None

            progress = (
                tqdm(
                    total=total_bytes,
                    unit="B",
                    unit_scale=True,
                    unit_divisor=1024,
                    desc=dest_path.name,
                    leave=False,
                )
                if tqdm is not None
                else None
            )

            try:
                with open(part_path, "wb") as out:
                    while True:
                        chunk = resp.read(CHUNK_SIZE)
                        if not chunk:
                            break
                        out.write(chunk)
                        if progress is not None:
                            progress.update(len(chunk))
            finally:
                if progress is not None:
                    progress.close()

        part_path.replace(dest_path)
        print(f"[ok] {dest_path}")
    except urllib.error.HTTPError as exc:
        if part_path.exists():
            part_path.unlink()
        hint = " (check scene name / asset / modality)" if exc.code == 404 else ""
        print(f"[error] HTTP {exc.code} for {url}{hint}", file=sys.stderr)
        return False
    except urllib.error.URLError as exc:
        if part_path.exists():
            part_path.unlink()
        print(f"[error] Network error for {url}: {exc.reason}", file=sys.stderr)
        return False
    except Exception as exc:  # pragma: no cover
        if part_path.exists():
            part_path.unlink()
        print(f"[error] Failed to download {dest_path}: {exc}", file=sys.stderr)
        return False

    if extract:
        return extract_archive(dest_path, extract_dir or dest_path.parent)
    return True


def build_jobs(args: argparse.Namespace, output_dir: Path) -> list[tuple[str, Path, Path]]:
    """Return list of (url, archive_dest_path, extract_dir) tuples."""
    jobs: list[tuple[str, Path, Path]] = []

    if args.mode == "slam":
        scenes = args.scenes or list(DEFAULT_SLAM_SCENES)
        modalities = args.modalities
        base_dir = output_dir / "slam"
        for scene in scenes:
            if args.include_calibration:
                calib_url = f"{SLAM_CALIB_BASE_URL}/{scene}.zip"
                calib_dest = base_dir / "calibration" / f"{scene}.zip"
                jobs.append((calib_url, calib_dest, base_dir / "calibration"))
            for mod in modalities:
                url = f"{SLAM_BASE_URL}/{scene}_{mod}.zip"
                dest = base_dir / "archives" / f"{scene}_{mod}.zip"
                jobs.append((url, dest, base_dir))
    else:
        scenes = args.scenes or list(DEFAULT_MVS_SCENES)
        assets = args.assets
        base_dir = output_dir / "mvs"
        for scene in scenes:
            for asset in assets:
                url = f"{MVS_BASE_URL}/{scene}_{asset}.7z"
                dest = base_dir / "archives" / f"{scene}_{asset}.7z"
                jobs.append((url, dest, base_dir / scene))

    return jobs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download ETH3D SLAM/RGB-D or high-res MVS laser-scan datasets into data/eth3d/."
    )
    parser.add_argument(
        "--mode",
        choices=("slam", "mvs"),
        default="slam",
        help="ETH3D track to download: 'slam' (RGB-D/mono/stereo) or 'mvs' (high-res DSLR + laser GT).",
    )
    parser.add_argument(
        "--scenes",
        nargs="+",
        default=None,
        help=(
            f"Scene names to download. Defaults: "
            f"slam={list(DEFAULT_SLAM_SCENES)}, mvs={list(DEFAULT_MVS_SCENES)}."
        ),
    )
    parser.add_argument(
        "--modalities",
        nargs="+",
        choices=SLAM_MODALITIES,
        default=["rgbd"],
        help="For --mode slam: which sensor archives to download (default: rgbd).",
    )
    parser.add_argument(
        "--include-calibration",
        action="store_true",
        help="For --mode slam: also download calibration/<scene>.zip.",
    )
    parser.add_argument(
        "--assets",
        nargs="+",
        choices=MVS_ASSETS,
        default=["dslr_undistorted", "dslr_scan_eval"],
        help="For --mode mvs: which archives per scene to download (default: dslr_undistorted dslr_scan_eval).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Target directory (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--extract",
        action="store_true",
        help="Extract downloaded archives (.zip natively; .7z requires 7z in PATH).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download archives even if they already exist.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned downloads without making network requests.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir: Path = args.output_dir.resolve()
    jobs = build_jobs(args, output_dir)

    print(f"Target: {output_dir} | Mode: {args.mode} | Archives: {len(jobs)}")
    ok_count = 0
    fail_count = 0
    for url, dest, extract_dir in jobs:
        ok = download_file(
            url,
            dest,
            force=args.force,
            dry_run=args.dry_run,
            extract=args.extract,
            extract_dir=extract_dir,
        )
        if ok:
            ok_count += 1
        else:
            fail_count += 1

    print(f"Done: {ok_count} succeeded, {fail_count} failed.")
    return 0 if fail_count == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
