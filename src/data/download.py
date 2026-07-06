"""Fetch NAB files (realAWSCloudwatch CPU CSV + combined_windows.json).

Downloads the primary AWS CloudWatch CPU utilization series and the anomaly
label file from the Numenta NAB GitHub repository into ``data/raw/``.

Primary series : ec2_cpu_utilization_5f5533.csv  (real EC2 instance CPU)
Plan B series  : ec2_cpu_utilization_fe7f93.csv  (3 anomaly windows; more
                 positive-class points if the SNN is starved in Phase 5)
Labels         : combined_windows.json           (anomaly time windows)

Files already present are left untouched (idempotent). Run:

    python -m src.data.download
"""

from __future__ import annotations

import argparse
from pathlib import Path

import requests

# Repo root = three levels up from this file (src/data/download.py -> repo).
REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = REPO_ROOT / "data" / "raw"

# Pin to a commit-agnostic branch ref. NAB's default branch is `master`.
NAB_BASE = "https://raw.githubusercontent.com/numenta/NAB/master"

PRIMARY_CSV = "ec2_cpu_utilization_5f5533.csv"
PLAN_B_CSV = "ec2_cpu_utilization_fe7f93.csv"

# Map of local filename -> remote URL.
FILES = {
    PRIMARY_CSV: f"{NAB_BASE}/data/realAWSCloudwatch/{PRIMARY_CSV}",
    "combined_windows.json": f"{NAB_BASE}/labels/combined_windows.json",
}


def download_file(url: str, dest: Path, *, force: bool = False) -> bool:
    """Download ``url`` to ``dest``. Returns True if a fetch happened.

    Skips the download when ``dest`` already exists and is non-empty, unless
    ``force`` is set. Writes atomically via a temporary file so an interrupted
    download never leaves a truncated file in place.
    """
    if dest.exists() and dest.stat().st_size > 0 and not force:
        print(f"[skip] {dest.name} already present ({dest.stat().st_size:,} bytes)")
        return False

    print(f"[get ] {dest.name} <- {url}")
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()

    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(resp.content)
    tmp.replace(dest)
    print(f"[ok  ] {dest.name} ({dest.stat().st_size:,} bytes)")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Download NAB CPU data + labels.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if files already exist.",
    )
    parser.add_argument(
        "--plan-b",
        action="store_true",
        help=f"Also download the Plan B series ({PLAN_B_CSV}).",
    )
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    targets = dict(FILES)
    if args.plan_b:
        targets[PLAN_B_CSV] = f"{NAB_BASE}/data/realAWSCloudwatch/{PLAN_B_CSV}"

    for name, url in targets.items():
        download_file(url, RAW_DIR / name, force=args.force)

    print(f"\nRaw data directory: {RAW_DIR}")


if __name__ == "__main__":
    main()
