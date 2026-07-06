"""Live demo panel for Page 1 (Phase 9.5).

--------------------------------------------------------------------------------
What "live" means here (honest by design)
--------------------------------------------------------------------------------
This panel replays the REAL held-out W2 test stream at an animated pace while the
alerts, spike raster and probabilities come from TRUE inference on the trained
checkpoint ``models/snn.pth`` (epoch 64) -- the actual model, not simulated data
and NOT the saved ``snn_test_predictions.npz`` arrays. ``compute_demo_data()``
loads the checkpoint and runs a genuine forward pass (``model(X,
return_spikes=True)`` + ``model.encode(X)``) over the 110 real test windows,
yielding:

  * the per-window anomaly probability (sigmoid of the readout logit),
  * the real delta-encoded input spikes (ON/OFF), and
  * the real LIF layer-1 / layer-2 spike trains.

The forward pass is deterministic, so recomputing it on every animation frame
would produce identical numbers; we therefore run it ONCE per session (cached in
``render()`` via ``st.cache_data``) purely so playback is smooth. This is still an
honest representation of the model's behaviour: every number shown is the real
checkpoint's output, computed in-app, and it reproduces the exact tuned-threshold
operating point recorded in ``models/metrics.json`` (verified in tests).

Alerts fire at the model's actual predicted positives using the TUNED threshold
read from ``metrics.json`` (max-F1 on the fit set, never the test set) -- not the
0.5 default silently. Because the SNN's recall is low (onset-only, per 3.4/5.4;
the exact value is computed from these predictions, not hardcoded), the animation
visibly catches the W2 onset and then goes silent across the flat plateau. That
limitation is shown, not smoothed over.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Make the repo root importable so ``src.*`` resolves regardless of the CWD
# Streamlit is launched from (mirrors the app-dir guard in app.py).
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import theme  # app-local; palette + (only used in render) streamlit helpers

METRICS_PATH = REPO_ROOT / "models" / "metrics.json"
CKPT_PATH = REPO_ROOT / "models" / "snn.pth"


# ---------------------------------------------------------------------------
# Thresholds -- read from metrics.json (single source of truth, not hardcoded).
# ---------------------------------------------------------------------------
def load_thresholds() -> tuple[float, float]:
    """Return (tuned_threshold, default_threshold) for the SNN from metrics.json."""
    with open(METRICS_PATH, encoding="utf-8") as f:
        m = json.load(f)
    snn = m["detection"]["snn"]
    return float(snn["tuned"]["threshold"]), float(snn["default"]["threshold"])


@dataclass(frozen=True)
class DemoData:
    """Everything the animation needs, all derived from real inference."""

    # Telemetry (test / W2 region).
    t_test: object            # pandas DatetimeIndex, len = n_test_points
    raw_test: np.ndarray      # raw CPU % over the test region
    # Per-window facts (stream order).
    rel_starts: np.ndarray    # window start index relative to the test region
    center_times: object      # per-window centre timestamp (DatetimeIndex)
    prob: np.ndarray          # P(anomaly) per window (real model output)
    pred: np.ndarray          # prob >= tuned_threshold
    y: np.ndarray             # per-window ground-truth label
    # Real spike trains for the raster (current-window rasters).
    enc: np.ndarray           # (N, T, 2) delta input spikes [ch0=ON, ch1=OFF]
    s1: np.ndarray            # (N, T, 32) LIF layer-1 spikes
    s2: np.ndarray            # (N, T, 16) LIF layer-2 spikes
    # Context.
    rel_anom_lo: int          # W2 span (relative indices) for shading
    rel_anom_hi: int
    win_len: int
    n_windows: int
    tuned_threshold: float
    default_threshold: float
    recall: float             # tp/(tp+fn) at the tuned threshold (real predictions)
    checkpoint_epoch: int


def compute_demo_data() -> DemoData:
    """Run REAL SNN inference over the held-out W2 test windows and package it.

    Loads ``models/snn.pth`` and runs a genuine forward pass over the 110 test
    windows (one batched pass; deterministic). Nothing here reads saved
    prediction arrays or simulates data.
    """
    import torch

    from src.data.dataset import (
        SPLIT_IDX,
        WINDOW_LEN,
        build_windowed_dataset,
        load_series_values,
    )
    from src.data.labels import point_labels_for_series
    from src.train.train_snn import load_snn

    model, ckpt = load_snn(CKPT_PATH)
    model.eval()

    _train_ws, test_ws, _scaler, meta = build_windowed_dataset()
    ts_full = meta["timestamps"]
    _, raw = load_series_values()
    _, y_point = point_labels_for_series()

    X = torch.from_numpy(np.ascontiguousarray(test_ws.X))      # (N, T) float32
    with torch.no_grad():
        logits, spk = model(X, return_spikes=True)
        enc = model.encode(X)
    prob = torch.sigmoid(logits).numpy().astype(np.float64)
    s1 = spk["s1"].numpy().astype(np.int8)
    s2 = spk["s2"].numpy().astype(np.int8)
    enc = enc.numpy().astype(np.int8)

    starts = test_ws.starts.astype(int)
    centers = starts + WINDOW_LEN // 2
    tuned_t, default_t = load_thresholds()

    # W2 span within the test region (from point labels, like evaluate.py).
    anom_idx = np.where(y_point[SPLIT_IDX:] == 1)[0]
    anom_lo, anom_hi = int(anom_idx.min()), int(anom_idx.max())

    # Recall at the tuned threshold, computed from THESE real predictions (not a
    # copied constant) -- what the caption reports.
    y_arr = test_ws.y.astype(int)
    pred_arr = prob >= tuned_t
    tp = int(((pred_arr) & (y_arr == 1)).sum())
    fn = int(((~pred_arr) & (y_arr == 1)).sum())
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    return DemoData(
        t_test=ts_full[SPLIT_IDX:],
        raw_test=raw[SPLIT_IDX:],
        rel_starts=starts - SPLIT_IDX,
        center_times=ts_full[centers],
        prob=prob,
        pred=prob >= tuned_t,
        y=test_ws.y.astype(int),
        enc=enc,
        s1=s1,
        s2=s2,
        rel_anom_lo=anom_lo,
        rel_anom_hi=anom_hi,
        win_len=WINDOW_LEN,
        n_windows=len(starts),
        tuned_threshold=tuned_t,
        default_threshold=default_t,
        recall=recall,
        checkpoint_epoch=int(ckpt["epoch"]),
    )


# ---------------------------------------------------------------------------
# Figure: telemetry (streaming) + current-window spike raster.
# ---------------------------------------------------------------------------
def frame_figure(data: DemoData, k: int):
    """Render the demo frame at window index ``k`` -> matplotlib Figure.

    Top    : raw CPU telemetry revealed up to the current window's end (the
             "streaming in" effect), W2 shaded, current-time marker, and any
             model alerts fired so far (green = within W2, amber = outside).
    Bottom : the spike raster for the CURRENT window -- real delta ON/OFF input
             spikes plus the real LIF layer-1 and layer-2 activity.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    # Chart is a seated PANEL (theme.SURFACE) with a darker plotting WELL
    # (theme.BG) -- the same depth treatment as src/viz/plots.py.
    FIG_BG, WELL, GRID = theme.SURFACE, theme.BG, theme.BORDER
    FG, SIGNAL, TICK = theme.FG, theme.FG_MUTED, theme.FG_DIM
    ON, OFF, ANOM = theme.ON, theme.OFF, theme.ANOM
    L1, L2, TP, FP = theme.SNN, theme.VIOLET, theme.SNN, theme.OFF

    T = data.win_len
    end = int(data.rel_starts[k] + T)          # exclusive reveal index
    t = data.t_test

    fig, (axT, axR) = plt.subplots(
        2, 1, figsize=(9.6, 8.0), facecolor=FIG_BG,
        gridspec_kw={"height_ratios": [1.5, 2.7], "hspace": 0.62})
    # Reserve header room so the legend row (placed ABOVE each title) is not
    # clipped by the figure top.
    fig.subplots_adjust(top=0.88)
    for ax in (axT, axR):
        ax.set_facecolor(WELL)
        ax.grid(True, color=GRID, linewidth=0.5, alpha=0.45)
        ax.tick_params(colors=TICK, labelsize=9.5)
        for sp in ax.spines.values():
            sp.set_color(GRID)

    # --- telemetry (revealed progressively) ---
    axT.axvspan(t[data.rel_anom_lo], t[data.rel_anom_hi], color=ANOM, alpha=0.16,
                label="labeled anomaly (W2)")
    axT.plot(t[:end], data.raw_test[:end], color=SIGNAL, lw=1.7)
    if end >= 1:
        axT.axvline(t[end - 1], color=FG, lw=1.0, ls="--", alpha=0.55)
    fired = np.where(data.pred[: k + 1])[0]
    for label, mask_val, col, mk in (("alert - within W2", 1, TP, "v"),
                                     ("alert - outside W2", 0, FP, "X")):
        js = [j for j in fired if data.y[j] == mask_val]
        if js:
            cx = [data.rel_starts[j] + T // 2 for j in js]
            axT.scatter([t[c] for c in cx], [data.raw_test[c] for c in cx],
                        marker=mk, s=95, color=col, zorder=5,
                        edgecolors=FIG_BG, linewidths=0.8, label=label)
    axT.set_xlim(t[0], t[-1])
    axT.set_ylabel("CPU %", color=FG, fontsize=10.5)
    axT.set_title("Telemetry  -  held-out W2 stream (replaying)",
                  color=FG, fontsize=12, loc="left", pad=8)
    # Legend sits on its own row ABOVE the title (title is left, legend is right,
    # on separate vertical bands) so the two never overlap regardless of width.
    axT.legend(loc="lower right", bbox_to_anchor=(1.0, 1.20), ncol=3,
               frameon=False, labelcolor=FG, fontsize=9, columnspacing=1.3,
               handletextpad=0.5)

    # --- current-window spike raster (real spikes) ------------------------
    # Each stage is its own BAND with real vertical gaps + a faint stripe, and
    # spikes are crisp vertical TICKS (not tiny dots). Position separates the
    # green<->amber pair (the CVD secondary encoding).
    LANE, GAP = 1.0, 5.0
    n_in, n_l1, n_l2 = 2, data.s1.shape[2], data.s2.shape[2]
    # y layout from the bottom up: layer2, gap, layer1, gap, input.
    l2_lo = 0.0
    l1_lo = l2_lo + n_l2 + GAP
    in_lo = l1_lo + n_l1 + GAP
    y_top = in_lo + n_in

    def _band_fill(lo, n, shade):
        axR.axhspan(lo, lo + n, color="#ffffff", alpha=shade, zorder=0)

    _band_fill(in_lo, n_in, 0.05)
    _band_fill(l1_lo, n_l1, 0.025)
    _band_fill(l2_lo, n_l2, 0.05)

    def _ticks(times, rows, base_lo, color):
        """Draw spike ticks: for each active (timestep, neuron) a short bar."""
        if len(times) == 0:
            return
        cy = base_lo + rows + 0.5
        axR.vlines(times, cy - LANE * 0.4, cy + LANE * 0.4, color=color,
                   lw=2.2, zorder=3)

    # input band: OFF on the lower lane, ON on the upper lane.
    off_t = np.where(data.enc[k][:, 1] == 1)[0]
    on_t = np.where(data.enc[k][:, 0] == 1)[0]
    _ticks(off_t, np.zeros_like(off_t), in_lo, OFF)
    _ticks(on_t, np.ones_like(on_t), in_lo, ON)
    # hidden layers.
    t1, r1 = np.where(data.s1[k] == 1)
    _ticks(t1, r1, l1_lo, L1)
    t2, r2 = np.where(data.s2[k] == 1)
    _ticks(t2, r2, l2_lo, L2)

    axR.set_ylim(-0.6, y_top + 0.6)
    axR.set_yticks([in_lo + n_in / 2, l1_lo + n_l1 / 2, l2_lo + n_l2 / 2])
    axR.set_yticklabels(["input (ON/OFF)", f"LIF layer 1 ({n_l1})",
                         f"LIF layer 2 ({n_l2})"], fontsize=9.5, color=FG)
    handles = [Line2D([0], [0], color=c, lw=2.6, label=lab)
               for c, lab in ((ON, "ON in"), (OFF, "OFF in"),
                              (L1, "layer 1"), (L2, "layer 2"))]
    # Legend on its own row ABOVE the title (see telemetry note above).
    axR.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 1.11),
               ncol=4, frameon=False, labelcolor=FG, fontsize=9,
               handletextpad=0.6, columnspacing=1.4)
    axR.set_xlim(-0.5, T - 0.5)
    axR.set_xlabel("timestep within current window (0-23)", color=FG, fontsize=10.5)
    axR.set_title(f"Spike raster  -  current window {k + 1}/{data.n_windows} "
                  "(real delta input + LIF activity)",
                  color=FG, fontsize=12, loc="left", pad=8)

    return fig


# ---------------------------------------------------------------------------
# Streamlit render (imports streamlit lazily so the compute/figure funcs above
# stay usable / testable without a running Streamlit context).
# ---------------------------------------------------------------------------
_PLAY_INTERVAL = 0.6  # seconds per window when auto-playing


def _alert_feed_html(data: DemoData, k: int) -> str:
    """Build the running alert log (newest first) as themed HTML."""
    fired = [j for j in np.where(data.pred[: k + 1])[0]]
    if not fired:
        return (f'<div style="color:{theme.FG_MUTED};font-size:0.9rem;'
                f'padding:0.4rem 0">No anomalies flagged yet.</div>')
    rows = []
    for j in reversed(fired):
        within = data.y[j] == 1
        accent = theme.SNN if within else theme.OFF
        tag = "within labeled W2" if within else "outside labeled anomaly"
        ts = data.center_times[j].strftime("%Y-%m-%d %H:%M")
        rows.append(
            f'<div style="border-left:3px solid {accent};background:{theme.SURFACE};'
            f'border-radius:6px;padding:0.5rem 0.8rem;margin:0.35rem 0;">'
            f'<span style="font-family:{theme.FONT_MONO};color:{theme.FG};'
            f'font-size:0.85rem">{ts}</span>'
            f'<span style="color:{theme.FG_MUTED};font-size:0.85rem">'
            f'&nbsp;&middot;&nbsp;anomaly detected&nbsp;&middot;&nbsp;'
            f'P(anomaly) = {data.prob[j]:.2f}&nbsp;&middot;&nbsp;{tag}</span></div>'
        )
    return "".join(rows)


def render() -> None:
    """Render the live demo panel (called from Page 1)."""
    import matplotlib.pyplot as plt
    import streamlit as st

    if not CKPT_PATH.exists():
        theme.placeholder("9.5", "Trained checkpoint models/snn.pth not found -- "
                          "train the SNN first (python -m src.train.train_snn).")
        return

    @st.cache_data(show_spinner="Running live SNN inference on models/snn.pth ...")
    def _data() -> DemoData:
        return compute_demo_data()

    data = _data()

    st.markdown(
        f'<p class="ss-lead">This runs the trained SNN '
        f'(<code>models/snn.pth</code>, epoch {data.checkpoint_epoch}) on the real '
        f'held-out W2 test stream -- the actual checkpoint, not a simulation or '
        f'saved predictions. Telemetry replays at an animated pace; the raster '
        f'shows the real delta-encoded input and real LIF spikes; alerts fire at '
        f'the model\'s actual positives using the tuned threshold '
        f'(theta = {data.tuned_threshold:.3f}) from metrics.json. Watch it catch '
        f'the anomaly onset and then fall silent across the flat plateau -- recall '
        f'is {data.recall:.3f} (onset-only), and that limit is shown, not '
        f'hidden.</p>',
        unsafe_allow_html=True,
    )

    st.session_state.setdefault("demo_k", 0)
    st.session_state.setdefault("demo_playing", False)
    ss = st.session_state

    # --- controls (outside the animated fragment: a click => full rerun) ---
    # At the end of the stream the run is FINISHED: Play/Step grey out and
    # Restart is the way to replay. This makes the completed state unambiguous.
    at_end = ss.demo_k >= data.n_windows - 1
    c1, c2, c3, _ = st.columns([1, 1, 1, 3])
    with c1:
        if st.button("Pause" if ss.demo_playing else "Play",
                     width='stretch', key="demo_play", disabled=at_end):
            ss.demo_playing = not ss.demo_playing
            st.rerun()
    with c2:
        if st.button("Step", width='stretch', key="demo_step", disabled=at_end):
            ss.demo_playing = False
            ss.demo_k = min(ss.demo_k + 1, data.n_windows - 1)
            st.rerun()
    with c3:
        if st.button("Restart", width='stretch', key="demo_restart"):
            ss.demo_k, ss.demo_playing = 0, False
            st.rerun()

    # --- animated body: reruns itself every _PLAY_INTERVAL while playing ---
    @st.fragment(run_every=_PLAY_INTERVAL if ss.demo_playing else None)
    def _body() -> None:
        s = st.session_state
        if s.demo_playing:
            if s.demo_k < data.n_windows - 1:
                s.demo_k += 1
            if s.demo_k >= data.n_windows - 1:
                # Reached the end: stop cleanly. Flip playing off and force a
                # FULL app rerun so the fragment's run_every is re-evaluated to
                # None -- a fragment self-rerun would keep the 0.6s timer alive
                # and the panel would appear to "load" forever on the last frame.
                s.demo_playing = False
                st.rerun()
        k = s.demo_k
        finished = k >= data.n_windows - 1

        st.progress((k + 1) / data.n_windows)
        prob = data.prob[k]
        alert = prob >= data.tuned_threshold
        when = data.center_times[k].strftime("%Y-%m-%d %H:%M")
        if finished:
            state_col, state_txt = theme.FG_MUTED, "finished"
        else:
            state_col = theme.ANOM if alert else theme.SNN
            state_txt = "ALERT" if alert else "silent"
        st.markdown(
            f'<div style="font-family:{theme.FONT_MONO};font-size:0.85rem;'
            f'color:{theme.FG_MUTED};margin:0.2rem 0 0.6rem 0">'
            f'window {k + 1}/{data.n_windows}&nbsp;&middot;&nbsp;{when}'
            f'&nbsp;&middot;&nbsp;P(anomaly) = {prob:.3f}'
            f'&nbsp;&middot;&nbsp;theta = {data.tuned_threshold:.3f}'
            f'&nbsp;&middot;&nbsp;<span style="color:{state_col};font-weight:650">'
            f'{state_txt}</span></div>',
            unsafe_allow_html=True,
        )
        if finished:
            st.markdown(
                f'<div style="border-left:3px solid {theme.SNN};'
                f'background:{theme.SURFACE};border-radius:6px;'
                f'padding:0.55rem 0.85rem;margin:0 0 0.7rem 0;color:{theme.FG};'
                f'font-size:0.9rem">Replay complete&nbsp;&middot;&nbsp;reached '
                f'window {data.n_windows}/{data.n_windows}. Holding on the final '
                f'state &mdash; press Restart to replay.</div>',
                unsafe_allow_html=True,
            )

        fig = frame_figure(data, k)
        st.pyplot(fig, width='stretch')
        plt.close(fig)

        st.markdown(
            f'<div class="ss-eyebrow" style="margin-top:0.8rem">Anomaly alerts</div>'
            f'{_alert_feed_html(data, k)}',
            unsafe_allow_html=True,
        )

    _body()
