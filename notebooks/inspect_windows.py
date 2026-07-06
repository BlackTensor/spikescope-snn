"""Sanity-check the windowing + labels (Phase 2.5).

Builds the windowed dataset and renders a few representative windows with their
labels, so we can visually confirm that:
  - windows carry the correct per-window label under the "any-anomalous" rule;
  - per-point labels line up with the anomaly region on the real signal;
  - onset windows (partially inside an anomaly) are correctly flagged positive.

Top panel: the full normalized TRAIN signal with anomaly window W1 shaded and
the chosen sample windows marked. Grid below: each chosen window, points colored
by their per-point label, titled with its per-window label / start index / time.

    python -m notebooks.inspect_windows      # writes assets/windows_sanity.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: write PNG, no display needed
import matplotlib.pyplot as plt
import numpy as np

from src.data.dataset import (
    SPLIT_IDX,
    WINDOW_LEN,
    build_windowed_dataset,
    normalize_series,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = REPO_ROOT / "assets"

# Dark-technical palette (aligns with the locked app aesthetic; no emojis).
BG = "#0e1117"
FG = "#c9d1d9"
GRID = "#30363d"
NORMAL = "#58a6ff"   # normal points
ANOM = "#f85149"     # anomalous points
ANOM_BAND = "#f85149"

# W1 anomaly region (train), from Phase 1.
W1_START, W1_END = 1171, 1371


def pick_windows(train_ws) -> list[tuple[int, str]]:
    """Choose representative window rows: normal, onset, and fully-inside W1.

    Returns list of (row_index_into_train_ws, description).
    """
    starts = train_ws.starts
    y = train_ws.y
    frac = train_ws.y_point.mean(axis=1)  # fraction of anomalous points per window

    picks: list[tuple[int, str]] = []

    # First positive window = the onset (partially inside W1).
    onset = int(np.flatnonzero(y == 1)[0])
    picks.append((onset, "onset (enters W1)"))

    # A fully-anomalous window (all 24 points inside W1), if one exists.
    full = np.flatnonzero(frac == 1.0)
    if full.size:
        picks.append((int(full[full.size // 2]), "fully inside W1"))

    # The exit window = last positive window (partially inside W1).
    exit_w = int(np.flatnonzero(y == 1)[-1])
    picks.append((exit_w, "exit (leaves W1)"))

    # Two clean normal windows: one well before W1, one well after it.
    before = int(np.flatnonzero((y == 0) & (starts + WINDOW_LEN < W1_START - 100))[-1])
    after = int(np.flatnonzero((y == 0) & (starts > W1_END + 100))[0])
    picks.append((before, "normal (before W1)"))
    picks.append((after, "normal (after W1)"))

    return picks


def main() -> None:
    ASSETS_DIR.mkdir(exist_ok=True)
    train_ws, _test_ws, _scaler, meta = build_windowed_dataset()
    ts, _raw, norm, _ = normalize_series()
    picks = pick_windows(train_ws)

    fig = plt.figure(figsize=(13, 8), facecolor=BG)
    gs = fig.add_gridspec(3, 3, height_ratios=[1.1, 1, 1], hspace=0.55, wspace=0.28)

    # --- Context panel: full train signal + W1 shaded + picked window spans ---
    ax_ctx = fig.add_subplot(gs[0, :])
    ax_ctx.set_facecolor(BG)
    ax_ctx.plot(np.arange(SPLIT_IDX), norm[:SPLIT_IDX], color=NORMAL, lw=0.7)
    ax_ctx.axvspan(W1_START, W1_END, color=ANOM_BAND, alpha=0.18, label="W1 anomaly")
    for row, _desc in picks:
        s = int(train_ws.starts[row])
        color = ANOM if train_ws.y[row] == 1 else FG
        ax_ctx.axvspan(s, s + WINDOW_LEN, color=color, alpha=0.35)
    ax_ctx.set_title("Train signal (normalized) with W1 shaded and sampled windows marked",
                     color=FG, fontsize=11)
    ax_ctx.set_xlabel("point index", color=FG, fontsize=9)
    ax_ctx.set_ylabel("normalized value", color=FG, fontsize=9)
    ax_ctx.legend(facecolor=BG, edgecolor=GRID, labelcolor=FG, fontsize=8, loc="upper left")

    # --- Per-window panels ---------------------------------------------------
    for i, (row, desc) in enumerate(picks):
        ax = fig.add_subplot(gs[1 + i // 3, i % 3])
        ax.set_facecolor(BG)
        x = train_ws.X[row]
        yp = train_ws.y_point[row]
        xs = np.arange(WINDOW_LEN)
        ax.plot(xs, x, color=GRID, lw=1.0, zorder=1)
        ax.scatter(xs[yp == 0], x[yp == 0], s=18, color=NORMAL, zorder=2, label="normal pt")
        ax.scatter(xs[yp == 1], x[yp == 1], s=18, color=ANOM, zorder=3, label="anomalous pt")
        s = int(train_ws.starts[row])
        lbl = int(train_ws.y[row])
        ax.set_title(f"{desc}\ny={lbl}  start_idx={s}  {ts[s]:%m-%d %H:%M}",
                     color=FG, fontsize=8.5)
        ax.tick_params(colors=FG, labelsize=7)
        for spine in ax.spines.values():
            spine.set_color(GRID)

    fig.suptitle("Phase 2.5 window sanity check (len=24, stride=12, rule='any-anomalous')",
                 color=FG, fontsize=13, y=0.98)
    out = ASSETS_DIR / "windows_sanity.png"
    fig.savefig(out, dpi=130, facecolor=BG, bbox_inches="tight")
    plt.close(fig)

    # Text confirmation alongside the image.
    print("=== 2.5 Window sanity check ===")
    print(f"train windows     : {meta['n_train_windows']}")
    for row, desc in picks:
        s = int(train_ws.starts[row])
        yp = train_ws.y_point[row]
        print(f"  row {row:>3}  start={s:>4} ({ts[s]:%m-%d %H:%M})  "
              f"y={int(train_ws.y[row])}  anom_pts={int(yp.sum()):>2}/{WINDOW_LEN}"
              f"  [{desc}]")
    print(f"saved             : {out}")


if __name__ == "__main__":
    main()
