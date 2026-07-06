"""Convert NAB anomaly windows to per-point binary labels.

NAB ships anomaly labels as time **windows** (``combined_windows.json``: a map
from series key to a list of ``[start, end]`` timestamp pairs). For point-wise
detection we need a binary label per sample, aligned 1:1 with the series
timestamps.

Convention: a point is anomalous (label 1) iff its timestamp falls inside any
window, bounds **inclusive** — matching NAB's own windowed scoring, where the
endpoints are part of the flagged region.

    python -m src.data.labels        # prints a conversion summary
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = REPO_ROOT / "data" / "raw"

PRIMARY_SERIES = "ec2_cpu_utilization_5f5533.csv"
DEFAULT_LABELS = RAW_DIR / "combined_windows.json"


def series_key(series_filename: str) -> str:
    """NAB label key for a realAWSCloudwatch series file."""
    return f"realAWSCloudwatch/{series_filename}"


def load_windows(
    series_filename: str,
    labels_path: Path = DEFAULT_LABELS,
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Return the anomaly windows for a series as (start, end) Timestamp pairs.

    Raises KeyError if the series key is absent from the label file (a silent
    empty list would hide a typo in the filename).
    """
    labels = json.loads(Path(labels_path).read_text())
    key = series_key(series_filename)
    if key not in labels:
        raise KeyError(f"{key!r} not found in {labels_path}")
    return [(pd.Timestamp(a), pd.Timestamp(b)) for a, b in labels[key]]


def windows_to_point_labels(
    timestamps: pd.Series | pd.DatetimeIndex,
    windows: list[tuple[pd.Timestamp, pd.Timestamp]],
) -> np.ndarray:
    """Map anomaly windows onto a binary label per timestamp (inclusive bounds).

    Returns an int8 array of shape ``(len(timestamps),)`` with 1 = anomalous.
    """
    ts = pd.DatetimeIndex(timestamps)
    labels = np.zeros(len(ts), dtype=np.int8)
    for start, end in windows:
        labels[(ts >= start) & (ts <= end)] = 1
    return labels


def point_labels_for_series(
    series_filename: str = PRIMARY_SERIES,
    raw_dir: Path = RAW_DIR,
    labels_path: Path = DEFAULT_LABELS,
) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """Load a series' timestamps and its aligned per-point binary labels."""
    df = pd.read_csv(Path(raw_dir) / series_filename, parse_dates=["timestamp"])
    ts = pd.DatetimeIndex(df["timestamp"])
    windows = load_windows(series_filename, labels_path)
    return ts, windows_to_point_labels(ts, windows)


def class_balance(y: np.ndarray) -> dict[str, float]:
    """Summarize class balance for a binary label array.

    Includes the majority-class ("always predict normal") accuracy, which is
    the number an accuracy-only claim would trivially hit — the reason this
    project scores with precision/recall/F1/PR-AUC instead.
    """
    y = np.asarray(y)
    n = int(y.size)
    n_pos = int((y == 1).sum())
    n_neg = n - n_pos
    pos_frac = n_pos / n if n else 0.0
    return {
        "n": n,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "pos_pct": 100 * pos_frac,
        "neg_pct": 100 * (1 - pos_frac),
        "imbalance_ratio": (n_neg / n_pos) if n_pos else float("inf"),
        "majority_baseline_acc": 100 * (1 - pos_frac),
    }


def main() -> None:
    ts, y = point_labels_for_series()
    windows = load_windows(PRIMARY_SERIES)

    n = len(y)
    n_pos = int(y.sum())
    print("=== Point-label conversion:", PRIMARY_SERIES, "===")
    print(f"points        : {n}")
    print(f"windows       : {len(windows)}")
    print(f"anomalous pts : {n_pos}")
    print(f"normal pts    : {n - n_pos}")
    print(f"anomalous %   : {100 * n_pos / n:.3f}%")

    # Per-window breakdown + cross-check that the union equals the total.
    per_window = []
    for i, (a, b) in enumerate(windows, 1):
        cnt = int(((ts >= a) & (ts <= b)).sum())
        per_window.append(cnt)
        print(f"  window {i}: {a} -> {b}  = {cnt} pts")
    print(f"sum per-window: {sum(per_window)}  (== anomalous pts: "
          f"{sum(per_window) == n_pos}; windows are disjoint here)")

    # Show the label transitions (0->1 and 1->0 edges) as a sanity check.
    edges = np.flatnonzero(np.diff(y.astype(int)) != 0)
    print("transition idx:", edges.tolist())
    for e in edges:
        print(f"  idx {e:>4}: {ts[e]}  y={y[e]}  ->  {ts[e + 1]}  y={y[e + 1]}")


if __name__ == "__main__":
    main()
