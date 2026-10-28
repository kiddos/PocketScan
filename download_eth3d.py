"""
Download script for the PeterDAI/eth3d dataset from Hugging Face.
Allows downloading specific sequences (e.g., 'terrace') or components (images, calibration, etc.)
without pulling the entire 200GB+ repository.
"""

import argparse
from pathlib import Path
from huggingface_hub import snapshot_download

AVAILABLE_SCENES = [
    "terrace",
    "courtyard",
    "delivery_area",
    "electro",
    "facade",
    "kicker",
    "meadow",
    "office",
    "pipes",
    "playground",
    "relief",
    "relief_2",
    "terrains",
]


def download_eth3d(
    sequence: str = "terrace",
    output_dir: str = "./data/eth3d",
    components: list[str] | None = None,
    token: str | None = None,
    max_workers: int = 8,
):
    """
    Download a sequence from PeterDAI/eth3d on Hugging Face.

    :param sequence: Sequence name (e.g., 'terrace', 'courtyard', etc.)
    :param output_dir: Local destination directory
    :param components: Optional subdirectories to include (e.g., ['images', 'dslr_calibration_undistorted']).
                       If None, downloads the entire sequence.
    :param token: Optional Hugging Face access token
    :param max_workers: Number of concurrent download workers
    """
    dest_path = Path(output_dir) / sequence
    dest_path.mkdir(parents=True, exist_ok=True)

    if components:
        allow_patterns = [f"{sequence}/{comp}/*" for comp in components]
    else:
        allow_patterns = [f"{sequence}/*"]

    print(f"Downloading sequence '{sequence}' from PeterDAI/eth3d...")
    print(f"Destination: {dest_path.resolve()}")
    print(f"Patterns: {allow_patterns}")

    snapshot_download(
        repo_id="PeterDAI/eth3d",
        repo_type="dataset",
        allow_patterns=allow_patterns,
        local_dir=str(Path(output_dir)),
        token=token,
        max_workers=max_workers,
    )
    print(f"Successfully downloaded '{sequence}' to {dest_path.resolve()}!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Download specific sequences/subsets from PeterDAI/eth3d dataset."
    )
    parser.add_argument(
        "--sequence",
        "-s",
        type=str,
        default="terrace",
        help=f"Sequence to download. Known sequences: {', '.join(AVAILABLE_SCENES)}",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        type=str,
        default="./data/eth3d",
        help="Root output directory where sequence folders will be stored.",
    )
    parser.add_argument(
        "--components",
        "-c",
        nargs="+",
        default=None,
        help="Specific components to download (e.g. images dslr_calibration_undistorted scan_clean ground_truth_depth). Omit to download everything for the sequence.",
    )
    parser.add_argument(
        "--token",
        "-t",
        type=str,
        default=None,
        help="Hugging Face access token (optional for public datasets).",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=8,
        help="Number of concurrent download workers (default: 8).",
    )

    args = parser.parse_args()

    download_eth3d(
        sequence=args.sequence,
        output_dir=args.output_dir,
        components=args.components,
        token=args.token,
        max_workers=args.max_workers,
    )
