#!/usr/bin/env python3
"""Download selected ScanNet++ scenes into PocketScan's `data/scannetpp/` directory.

ScanNet++ requires accepting the Terms of Use at:
  https://scannetpp.mlsg.cit.tum.de/scannetpp/

After approval, you receive a personal download token. Pass it via the
`SCANNETPP_TOKEN` environment variable (recommended) or `--token`.

Examples:
  # Preview planned downloads without hitting the network:
  SCANNETPP_TOKEN=dummy uv run python scripts/benchmark/download_scannetpp.py \
      --scene-ids 09c1414f1b --dry-run

  # Download 2 validation scenes with minimal GT mesh + iPhone ARKit assets:
  SCANNETPP_TOKEN=YOUR_TOKEN uv run python scripts/benchmark/download_scannetpp.py \
      --split nvs_sem_val --max-scenes 2 --preset minimal

  # Download custom assets for specific scenes:
  SCANNETPP_TOKEN=YOUR_TOKEN uv run python scripts/benchmark/download_scannetpp.py \
      --scene-ids 09c1414f1b 56a0ec536c \
      --assets scans/mesh_aligned_0.05.ply iphone/rgb.mkv iphone/pose_intrinsic_imu.json
"""

from __future__ import annotations

import argparse
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    tqdm = None

DEFAULT_URL_TEMPLATE = (
    "https://kaldir.vc.in.tum.de/scannetpp/download?token={token}&file={file}"
)
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[2] / "data" / "scannetpp"
CHUNK_SIZE = 1024 * 1024  # 1 MiB

ASSET_PRESETS: dict[str, list[str]] = {
    # Smallest set for PocketScan eval: laser GT mesh + iPhone video & ARKit poses/intrinsics.
    "minimal": [
        "scans/mesh_aligned_0.05.ply",
        "iphone/rgb.mkv",
        "iphone/pose_intrinsic_imu.json",
    ],
    # Adds iPhone LiDAR depth and COLMAP camera files.
    "full-iphone": [
        "scans/mesh_aligned_0.05.ply",
        "scans/mesh_aligned_0.05_semantic.ply",
        "iphone/rgb.mkv",
        "iphone/depth.bin",
        "iphone/pose_intrinsic_imu.json",
        "iphone/colmap/cameras.txt",
        "iphone/colmap/images.txt",
    ],
    # Adds DSLR undistorted images and transforms for high-res reference.
    "dslr": [
        "scans/mesh_aligned_0.05.ply",
        "dslr/nerfstudio/transforms_undistorted.json",
        "dslr/resized_undistorted_images.zip",
    ],
}


def build_url(url_template: str, token: str, rel_file: str) -> str:
    return url_template.format(
        token=urllib.parse.quote(token, safe=""),
        file=urllib.parse.quote(rel_file, safe="/"),
    )


def mask_token(url: str, token: str) -> str:
    if not token:
        return url
    return url.replace(urllib.parse.quote(token, safe=""), "***TOKEN***").replace(
        token, "***TOKEN***"
    )


def download_file(
    url: str,
    dest_path: Path,
    *,
    token: str,
    force: bool = False,
    dry_run: bool = False,
    extract_zip: bool = False,
) -> bool:
    """Download a single file atomically. Returns True if downloaded/present, False on error."""
    if dest_path.exists() and not force:
        print(f"[skip] {dest_path} (already exists)")
        return True

    if dry_run:
        print(f"[dry-run] {mask_token(url, token)} -> {dest_path}")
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
        hint = ""
        if exc.code in (401, 403):
            hint = " (check that your ScanNet++ token is valid and not expired)"
        elif exc.code == 404:
            hint = " (check asset name, scene ID, or --url-template)"
        print(
            f"[error] HTTP {exc.code} for {mask_token(url, token)}{hint}",
            file=sys.stderr,
        )
        return False
    except urllib.error.URLError as exc:
        if part_path.exists():
            part_path.unlink()
        print(
            f"[error] Network error for {mask_token(url, token)}: {exc.reason}",
            file=sys.stderr,
        )
        return False
    except Exception as exc:  # pragma: no cover
        if part_path.exists():
            part_path.unlink()
        print(f"[error] Failed to download {dest_path}: {exc}", file=sys.stderr)
        return False

    if extract_zip and dest_path.suffix.lower() == ".zip":
        try:
            with zipfile.ZipFile(dest_path, "r") as zf:
                zf.extractall(dest_path.parent)
            print(f"[unzip] extracted {dest_path} -> {dest_path.parent}")
        except zipfile.BadZipFile:
            print(f"[error] Corrupt zip archive: {dest_path}", file=sys.stderr)
            return False

    return True


def load_split_scene_ids(
    split_name: str,
    output_dir: Path,
    url_template: str,
    token: str,
    *,
    force: bool = False,
    dry_run: bool = False,
) -> list[str]:
    rel_split = f"splits/{split_name}.txt"
    split_path = output_dir / rel_split
    if not split_path.exists() or force:
        if dry_run:
            print(
                f"[dry-run] Would fetch split file: "
                f"{mask_token(build_url(url_template, token, rel_split), token)} -> {split_path}"
            )
            return []
        ok = download_file(
            build_url(url_template, token, rel_split),
            split_path,
            token=token,
            force=force,
            dry_run=dry_run,
        )
        if not ok:
            raise RuntimeError(f"Could not download split file: {rel_split}")

    ids = [
        line.strip()
        for line in split_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    return ids


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download ScanNet++ scenes into PocketScan's data/scannetpp/ folder."
    )
    parser.add_argument(
        "--token",
        default=os.environ.get("SCANNETPP_TOKEN", ""),
        help="ScanNet++ download token (defaults to SCANNETPP_TOKEN env var).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Target directory (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--url-template",
        default=DEFAULT_URL_TEMPLATE,
        help=(
            "Authenticated URL template with {token} and {file} placeholders. "
            "Override if your ScanNet++ approval email uses a different endpoint (e.g. v2)."
        ),
    )

    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--scene-ids",
        nargs="+",
        help="Explicit ScanNet++ scene IDs to download.",
    )
    group.add_argument(
        "--split",
        help="Split name under splits/ (e.g. nvs_sem_val, nvs_sem_train, sem_test).",
    )

    parser.add_argument(
        "--max-scenes",
        type=int,
        default=None,
        help="Limit the number of scenes downloaded (useful for small subsets).",
    )
    parser.add_argument(
        "--preset",
        choices=sorted(ASSET_PRESETS.keys()),
        default="minimal",
        help="Predefined per-scene asset set (default: minimal).",
    )
    parser.add_argument(
        "--assets",
        nargs="+",
        default=None,
        help="Override --preset with explicit per-scene relative asset paths.",
    )
    parser.add_argument(
        "--extract-zip",
        action="store_true",
        help="Extract any downloaded .zip files in place.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download files even if they already exist locally.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned downloads (with masked token) without making network requests.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    token = args.token.strip()
    if not token and not args.dry_run:
        print(
            "Error: Missing ScanNet++ download token.\n"
            "Request access at https://scannetpp.mlsg.cit.tum.de/scannetpp/ and pass "
            "SCANNETPP_TOKEN=<token> or --token <token>.",
            file=sys.stderr,
        )
        return 1

    if args.max_scenes is not None and args.max_scenes <= 0:
        print("Error: --max-scenes must be a positive integer.", file=sys.stderr)
        return 1

    output_dir: Path = args.output_dir.resolve()
    assets: list[str] = args.assets if args.assets is not None else ASSET_PRESETS[args.preset]

    if args.scene_ids:
        scene_ids = list(dict.fromkeys(args.scene_ids))
    else:
        try:
            scene_ids = load_split_scene_ids(
                args.split,
                output_dir,
                args.url_template,
                token,
                force=args.force,
                dry_run=args.dry_run,
            )
        except RuntimeError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        if args.dry_run and not scene_ids:
            print(
                f"[dry-run] Per-scene assets for split '{args.split}': {', '.join(assets)}"
            )
            return 0

    if args.max_scenes is not None:
        scene_ids = scene_ids[: args.max_scenes]

    print(
        f"Target: {output_dir} | Scenes: {len(scene_ids)} | "
        f"Assets/scene: {len(assets)} ({', '.join(assets)})"
    )

    ok_count = 0
    fail_count = 0
    for scene_id in scene_ids:
        for asset in assets:
            rel_file = f"data/{scene_id}/{asset}"
            url = build_url(args.url_template, token, rel_file)
            dest = output_dir / "data" / scene_id / asset
            ok = download_file(
                url,
                dest,
                token=token,
                force=args.force,
                dry_run=args.dry_run,
                extract_zip=args.extract_zip,
            )
            if ok:
                ok_count += 1
            else:
                fail_count += 1

    print(f"Done: {ok_count} succeeded, {fail_count} failed.")
    return 0 if fail_count == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
