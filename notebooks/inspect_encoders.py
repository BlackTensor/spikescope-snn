"""Visualize raw signal -> spike train for both encoders, side by side (Phase 3.3).

Renders the real normalized CPU signal above the spike raster it produces under
each encoder, so the encoding *principle* is visible at a glance:

  - delta (change-based): fires on transitions -- bursts at edges/spikes, silent
    on stationary stretches. Deterministic.
  - rate  (level-based):  fires in proportion to how far the signal sits from the
    baseline mean -- keeps firing on a sustained offset. Stochastic (Poisson).

We deliberately show TWO real regions because the two NAB anomalies have
different character, and that is the whole point:
  - W1 (train)  ~ a spiky / high-variance anomaly at roughly baseline level
                  -> lots of *change* (delta active) but little *offset* (rate ~ baseline).
  - W2 (test)   ~ a genuine downward *level shift*
                  -> sustained *offset* (rate active) with less per-step *change* (delta sparse).
Neither encoder is universally denser; density depends on the anomaly type.
Both encoders are run on the raw contiguous slice (delta's reference and rate's
draws stream across the whole slice), i.e. exactly as they would see a stream.

    python -m notebooks.inspect_encoders      # writes assets/encoders_comparison.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: write PNG, no display needed
import matplotlib.pyplot as plt
import numpy as np

from src.data.dataset import SPLIT_IDX, normalize_series
from src.encoding.delta import DELTA_THRESHOLD, delta_encode, spike_rate
from src.encoding.rate import RATE_Z_SAT, rate_encode

REPO_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = REPO_ROOT / "assets"

# Dark-technical palette (aligns with the locked app aesthetic; no emojis).
BG = "#0e1117"
FG = "#c9d1d9"
GRID = "#30363d"
SIGNAL = "#8b949e"
ON = "#58a6ff"        # rise / ON channel
OFF = "#f0883e"       # fall / OFF channel
ANOM_BAND = "#f85149"

# The two anomaly regions (point-index windows, from Phase 1), each padded with
# baseline on both sides so onset/offset are visible.
REGIONS = [
    ("W1  (train, spiky anomaly)", 1051, 1491, 1171, 1371),
    ("W2  (test, level shift)", 2710, 3150, 2830, 3030),
]


def draw_signal(ax, xs, sig, a_lo, a_hi) -> None:
    ax.set_facecolor(BG)
    ax.plot(xs, sig, color=SIGNAL, lw=0.8)
    ax.axvspan(a_lo, a_hi, color=ANOM_BAND, alpha=0.16)
    ax.axhline(0.0, color=GRID, lw=0.6, ls="--")
    ax.set_ylabel("norm\nvalue", color=FG, fontsize=8)
    ax.tick_params(colors=FG, labelsize=7, labelbottom=False)
    for sp in ax.spines.values():
        sp.set_color(GRID)


def draw_raster(ax, xs, spikes, a_lo, a_hi, density) -> None:
    """Two-row ON/OFF raster; OFF drawn below ON, sharing the slice x-axis."""
    ax.set_facecolor(BG)
    ax.axvspan(a_lo, a_hi, color=ANOM_BAND, alpha=0.16)
    on_x = xs[spikes[:, 0] == 1]
    off_x = xs[spikes[:, 1] == 1]
    ax.vlines(on_x, 0.55, 0.95, color=ON, lw=0.8)
    ax.vlines(off_x, 0.05, 0.45, color=OFF, lw=0.8)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.75])
    ax.set_yticklabels(["OFF", "ON"], color=FG, fontsize=7)
    ax.set_xlabel("point index", color=FG, fontsize=8)
    ax.tick_params(colors=FG, labelsize=7)
    for sp in ax.spines.values():
        sp.set_color(GRID)
    ax.text(0.99, 0.5, f"density {density:.3f}", transform=ax.transAxes,
            ha="right", va="center", color=FG, fontsize=8,
            bbox=dict(boxstyle="round,pad=0.25", fc=BG, ec=GRID))


def main() -> None:
    ASSETS_DIR.mkdir(exist_ok=True)
    ts, _raw, norm, _ = normalize_series()

    fig = plt.figure(figsize=(14, 9), facecolor=BG)
    # 2 regions (rows) x 2 encoders (cols); each cell = signal over raster.
    outer = fig.add_gridspec(2, 2, hspace=0.32, wspace=0.16)

    col_titles = [f"DELTA  (change-based, theta={DELTA_THRESHOLD}, deterministic)",
                  f"RATE  (level-based, z_sat={RATE_Z_SAT}, stochastic)"]
    encoders = [
        lambda s: delta_encode(s, DELTA_THRESHOLD, "onoff"),
        lambda s: rate_encode(s, RATE_Z_SAT, "onoff"),
    ]

    summary: list[str] = []
    for r, (name, lo, hi, a_lo, a_hi) in enumerate(REGIONS):
        sig = norm[lo:hi]
        xs = np.arange(lo, hi)
        for c, (ctitle, enc) in enumerate(zip(col_titles, encoders)):
            inner = outer[r, c].subgridspec(2, 1, height_ratios=[1.0, 0.9], hspace=0.08)
            ax_sig = fig.add_subplot(inner[0])
            ax_ras = fig.add_subplot(inner[1], sharex=ax_sig)

            spikes = enc(sig)
            dens = spike_rate(spikes)
            draw_signal(ax_sig, xs, sig, a_lo, a_hi)
            draw_raster(ax_ras, xs, spikes, a_lo, a_hi, dens)
            ax_sig.set_title(f"{name}\n{ctitle}", color=FG, fontsize=9.5, pad=6)
            summary.append(f"{name:28s} | {ctitle.split('(')[0].strip():5s} density={dens:.3f}")

    fig.suptitle(
        "Phase 3.3  Raw signal -> spike train: delta (change) vs rate (level), "
        "on two real anomaly regions",
        color=FG, fontsize=13, y=0.975)
    out = ASSETS_DIR / "encoders_comparison.png"
    fig.savefig(out, dpi=130, facecolor=BG, bbox_inches="tight")
    plt.close(fig)

    print("=== 3.3 Encoder comparison (raw signal -> spikes, side by side) ===")
    for line in summary:
        print("  " + line)
    print(f"  split_idx (train/test boundary) = {SPLIT_IDX}; both regions padded "
          "with baseline around the anomaly.")
    print(f"saved             : {out}")


if __name__ == "__main__":
    main()
