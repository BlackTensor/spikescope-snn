"""Inspect the primary NAB CPU series and visualize its anomaly windows.

Prints shape / time range / sampling / sample rows / value stats for
``ec2_cpu_utilization_5f5533.csv`` and saves a plot of the raw signal with the
labeled anomaly windows shaded, so the labels can be confirmed visually.

    python -m notebooks.inspect_raw
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: write PNG, no display needed
import matplotlib.pyplot as plt
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw"
ASSETS_DIR = REPO_ROOT / "assets"

SERIES = "ec2_cpu_utilization_5f5533.csv"
LABEL_KEY = f"realAWSCloudwatch/{SERIES}"


def main() -> None:
    df = pd.read_csv(RAW_DIR / SERIES, parse_dates=["timestamp"])

    # --- Basic structure ---------------------------------------------------
    print("=== Structure ===")
    print("shape       :", df.shape)
    print("columns     :", list(df.columns))
    print("dtypes      :\n", df.dtypes.to_string())

    # --- Time range / sampling --------------------------------------------
    deltas = df["timestamp"].diff().dropna()
    print("\n=== Time range ===")
    print("start       :", df["timestamp"].iloc[0])
    print("end         :", df["timestamp"].iloc[-1])
    print("duration    :", df["timestamp"].iloc[-1] - df["timestamp"].iloc[0])
    print("median step :", deltas.median())
    print("unique steps:", deltas.value_counts().head().to_dict())
    print("gaps > step :", int((deltas > deltas.median()).sum()))

    # --- Sample rows -------------------------------------------------------
    print("\n=== Head ===")
    print(df.head().to_string(index=False))
    print("\n=== Tail ===")
    print(df.tail().to_string(index=False))

    # --- Value stats -------------------------------------------------------
    print("\n=== Value stats (CPU %) ===")
    print(df["value"].describe().to_string())
    print("n NaN       :", int(df["value"].isna().sum()))

    # --- Anomaly windows ---------------------------------------------------
    labels = json.loads((RAW_DIR / "combined_windows.json").read_text())
    windows = labels[LABEL_KEY]
    windows = [(pd.Timestamp(a), pd.Timestamp(b)) for a, b in windows]
    print("\n=== Anomaly windows ===")
    for i, (a, b) in enumerate(windows, 1):
        n_pts = int(df["timestamp"].between(a, b).sum())
        print(f"window {i}: {a} -> {b}  ({b - a}, {n_pts} points)")

    # --- Plot --------------------------------------------------------------
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(13, 4.5))
    ax.plot(df["timestamp"], df["value"], color="#4da3ff", lw=0.8, label="CPU utilization")
    for i, (a, b) in enumerate(windows):
        ax.axvspan(a, b, color="#ff5555", alpha=0.22,
                   label="labeled anomaly" if i == 0 else None)
    ax.set_title(f"NAB realAWSCloudwatch — {SERIES}", fontsize=11)
    ax.set_xlabel("time")
    ax.set_ylabel("CPU utilization (%)")
    ax.legend(loc="upper right", fontsize=9)
    ax.margins(x=0.01)
    fig.tight_layout()

    out = ASSETS_DIR / "raw_signal_5f5533.png"
    fig.savefig(out, dpi=130)
    print(f"\nSaved plot -> {out}")


if __name__ == "__main__":
    main()
