"""Visualization library (Phase 8.1): four export-quality plot types.

--------------------------------------------------------------------------------
What this is
--------------------------------------------------------------------------------
A small, reusable library of the four plots the project needs, in ONE consistent
dark-technical visual language (the same palette used across the earlier assets:
encoders_comparison.png, lif_dynamics.png, the training curves, the prediction
plots). Phase 9's Streamlit app imports these functions.

    (a) plot_raw_telemetry     -- raw CPU telemetry with anomaly regions shaded
    (b) plot_spike_raster      -- ON/OFF spike raster over a signal
    (c) plot_energy_comparison -- SNN vs LSTM energy / operation bars
    (d) plot_predictions_timeline -- per-window predictions vs ground truth

Design rules honoured here:
  * Each plotting function is PURE -- it takes already-loaded arrays / dicts and
    returns a matplotlib ``Figure``. It never trains, evaluates, or otherwise
    recomputes a model.
  * Everything renders from SAVED artifacts: the raw NAB CSV (via the data
    loaders), ``models/metrics.json`` (the headline numbers, Phase 7.4), and the
    saved per-window prediction arrays ``models/{model}_test_predictions.npz``
    (Phase 5.4 / 6.3). The ``load_*`` helpers below read those; the plot
    functions themselves only draw.
  * No emojis. Dark-technical palette, generous spacing, export-quality DPI.

Run ``python -m src.viz.plots`` to render one example of each of the four types
into ``assets/`` from the saved artifacts (the verification for Phase 8.1).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: write PNGs, no display needed
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
ASSETS_DIR = REPO_ROOT / "assets"
MODELS_DIR = REPO_ROOT / "models"

# ============================================================================
# Shared dark-technical aesthetic (identical palette to the existing assets)
# ============================================================================
# Palette conformance (Phase 8.2): validated with the dataviz palette checker.
# The project palette is LOCKED (technical accent hues, per CLAUDE.md), so its
# mid-lightness hues sit outside the checker's categorical lightness band -- an
# accepted, documented consequence of the locked aesthetic, not an oversight.
# One pairing needs care: SNN-green (#3fb950) and amber (#f0883e) are close under
# red-green color-vision deficiency (protan dE ~7.7, in the 8-12 floor band), so
# EVERYWHERE those two co-occur we add secondary (non-color) encoding: the energy
# bars use fixed position + per-bar value labels + legend; the predictions
# timeline uses distinct MARKER SHAPES (filled triangle vs cross) for TP vs FP;
# the spike raster puts each channel on its own ROW (position). Blue (#58a6ff)
# vs amber separates cleanly (dE ~98). No emojis; text in ink.
#
# Redesign: the neutral ground moved from flat near-black to a layered navy-slate
# (kept byte-identical to app/theme.py so the app and PNG assets read as ONE
# product). A chart is a seated PANEL (FIG_BG) with a slightly darker plotting
# WELL (AX_BG) for subtle depth. Accent hues are unchanged (locked meaning).
FIG_BG = "#161c28"    # figure background -- the chart's panel surface
AX_BG = "#0f1420"     # axes background -- the darker plotting well (depth)
BG = FIG_BG           # back-compat alias (legend frames, text bboxes, _save)
FG = "#e6edf3"        # foreground text / titles
TICK = "#6b7889"      # tertiary ink for tick labels (recessive)
GRID = "#2b3648"      # gridlines, spines (softer, bluer)
SIGNAL = "#9aa7b8"    # the telemetry trace (neutral)
ON = "#58a6ff"        # ON / rise channel, probability trace (brand blue)
OFF = "#f0883e"       # OFF / fall channel, false-positive marker (amber)
ANOM = "#f85149"      # anomaly band / miss (red)
TP = "#3fb950"        # true positive, the efficient SNN (green)
TUNED_LINE = "#a371f7"  # tuned-threshold line (violet)
DEFAULT_LINE = "#e6edf3"  # default-threshold line (foreground)

# Model identities for comparison bars (SNN = the efficient one -> green).
SNN_COLOR = "#3fb950"
LSTM_COLOR = "#f0883e"

# Shared mark specs -- applied consistently so every panel feels like one system.
LINE_W = 1.6          # data line weight
SPIKE_W = 2.2         # spike-tick weight (crisp, readable)
MARK_S = 90           # predicted-positive marker area
TICK_SIZE = 10.5      # tick-label size
LABEL_SIZE = 11.5     # axis-label size
LEGEND_SIZE = 10      # legend text size

# Typography: keep a single, calm technical face across every figure, sized up
# from the cramped defaults for readability.
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": LABEL_SIZE,
    "figure.titlesize": 15,
})


def _style_axes(ax) -> None:
    """Apply the shared dark-technical styling to a single Axes."""
    ax.set_facecolor(AX_BG)
    ax.grid(True, color=GRID, linewidth=0.6, alpha=0.5)
    ax.tick_params(colors=TICK, labelsize=TICK_SIZE)
    for spine in ax.spines.values():
        spine.set_color(GRID)
    ax.title.set_color(FG)
    ax.xaxis.label.set_color(FG)
    ax.yaxis.label.set_color(FG)


def _legend(ax, *, above: bool = False, ncol: int = 1, **kw) -> None:
    """A legend styled for the dark panel.

    ``above=True`` lifts the legend OUT of the plotting area into the strip just
    above the axes (frameless, right-aligned), so it never collides with data --
    pair it with a left-aligned ``ax.set_title(..., loc="left")``. Otherwise a
    conventional framed legend on the panel surface.
    """
    if above:
        leg = ax.legend(
            loc="lower right", bbox_to_anchor=(1.0, 1.01), ncol=ncol,
            frameon=False, labelcolor=FG, fontsize=LEGEND_SIZE,
            handletextpad=0.5, columnspacing=1.4, **kw)
    else:
        leg = ax.legend(facecolor=FIG_BG, edgecolor=GRID, labelcolor=FG,
                        fontsize=LEGEND_SIZE, ncol=ncol, **kw)
        if leg is not None:
            leg.get_frame().set_alpha(0.92)


def _new_fig(nrows: int = 1, ncols: int = 1, **kw) -> tuple:
    """A dark-panel figure + axes with the palette applied."""
    fig, axes = plt.subplots(nrows, ncols, facecolor=FIG_BG, **kw)
    ax_iter = axes.ravel() if hasattr(axes, "ravel") else [axes]
    for ax in ax_iter:
        _style_axes(ax)
    return fig, axes


def _save(fig: Figure, out: Path) -> Path:
    """Export a figure at portfolio quality on the dark background."""
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, facecolor=BG, bbox_inches="tight")
    plt.close(fig)
    return out


# ============================================================================
# (a) Raw telemetry with anomaly regions
# ============================================================================
def plot_raw_telemetry(
    ts,
    values: np.ndarray,
    regions=None,
    *,
    split_index: int | None = None,
    ylabel: str = "CPU %",
    title: str = "Server telemetry with labeled anomaly regions",
    ax=None,
) -> Figure:
    """Raw univariate telemetry with anomaly windows shaded.

    Parameters
    ----------
    ts        : x-axis values (timestamps or indices), 1:1 with ``values``.
    values    : the raw signal.
    regions   : iterable of ``(lo, hi, label)`` index spans to shade as anomalies
                (indices into ``values``). ``None`` -> no shading.
    split_index : optional index at which to draw the train/test boundary.
    """
    if ax is None:
        fig, ax = _new_fig(figsize=(14, 4.8))
    else:
        fig = ax.figure
        _style_axes(ax)

    ax.plot(ts, values, color=SIGNAL, lw=LINE_W, label="telemetry")

    if regions:
        for i, (lo, hi, label) in enumerate(regions):
            ax.axvspan(ts[lo], ts[hi], color=ANOM, alpha=0.18,
                       label="labeled anomaly" if i == 0 else None)
            # A slim anchor line at the onset makes the window edge legible.
            ax.axvline(ts[lo], color=ANOM, lw=0.9, alpha=0.5)

    if split_index is not None and 0 < split_index < len(values):
        ax.axvline(ts[split_index], color=ON, lw=1.3, ls="--", alpha=0.85,
                   label="train / test split")

    ax.set_ylabel(ylabel)
    ax.set_xlabel("time")
    ax.set_title(title, loc="left", pad=12)
    ax.margins(x=0.01)
    _legend(ax, above=True, ncol=3)
    fig.tight_layout()
    return fig


# ============================================================================
# (b) Spike raster
# ============================================================================
def plot_spike_raster(
    spikes: np.ndarray,
    *,
    signal: np.ndarray | None = None,
    start_index: int = 0,
    channel_labels=("ON", "OFF"),
    anomaly_span=None,
    title: str = "Delta spike raster (event-driven encoding)",
) -> Figure:
    """ON/OFF spike raster, optionally above the signal that produced it.

    Parameters
    ----------
    spikes    : int array ``(T, C)`` of 0/1 spikes (C channels, e.g. ON/OFF).
    signal    : optional ``(T,)`` trace drawn in a panel above the raster.
    start_index : absolute index of ``spikes[0]`` (for the x-axis).
    anomaly_span : optional ``(lo, hi)`` absolute-index span to shade.

    The raster draws one row per channel; a spike is a short vertical tick. The
    firing density (fraction of raster slots active) is annotated -- this is the
    same sparsity figure the energy analysis rests on.
    """
    spikes = np.asarray(spikes)
    if spikes.ndim != 2:
        raise ValueError(f"spikes must be (T, C); got shape {spikes.shape}")
    T, C = spikes.shape
    xs = np.arange(start_index, start_index + T)
    density = float(spikes.mean())

    if signal is not None:
        fig = plt.figure(figsize=(13, 6.0), facecolor=FIG_BG)
        gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.05], hspace=0.24)
        ax_sig = fig.add_subplot(gs[0])
        ax = fig.add_subplot(gs[1], sharex=ax_sig)
        _style_axes(ax_sig)
        ax_sig.plot(xs, signal, color=SIGNAL, lw=LINE_W)
        ax_sig.axhline(0.0, color=GRID, lw=0.6, ls="--")
        if anomaly_span is not None:
            ax_sig.axvspan(anomaly_span[0], anomaly_span[1], color=ANOM, alpha=0.18)
        ax_sig.set_ylabel("normalized\nvalue")
        ax_sig.tick_params(labelbottom=False)
        ax_sig.set_title(title, loc="left", pad=10)
    else:
        fig, ax = _new_fig(figsize=(13, 3.6))
        ax.set_title(title, loc="left", pad=10)
    _style_axes(ax)

    # Each channel gets its own ROW with real vertical separation; a subtle
    # alternating stripe behind each row makes the bands read as distinct blocks
    # (and the per-row position is the CVD secondary encoding for green<->amber).
    row_colors = [ON, OFF, TP, TUNED_LINE]
    band = 1.0 / C
    fill_frac = 0.34          # fraction of the row the tick occupies (breathing room)
    for c in range(C):
        centre = 1.0 - (c + 0.5) * band
        lo = centre - fill_frac * band
        hi = centre + fill_frac * band
        if c % 2 == 1:        # stripe on alternate rows
            ax.axhspan(1.0 - (c + 1) * band, 1.0 - c * band,
                       color="#ffffff", alpha=0.03, zorder=0)
        fired = xs[spikes[:, c] == 1]
        ax.vlines(fired, lo, hi, color=row_colors[c % len(row_colors)],
                  lw=SPIKE_W, zorder=3)

    if anomaly_span is not None:
        ax.axvspan(anomaly_span[0], anomaly_span[1], color=ANOM, alpha=0.14,
                   zorder=1, label="labeled anomaly")
        _legend(ax, above=True, ncol=1)

    ax.set_ylim(0, 1)
    ax.set_yticks([1.0 - (c + 0.5) * band for c in range(C)])
    ax.set_yticklabels(list(channel_labels)[:C])
    ax.set_xlabel("point index")
    ax.set_xlim(xs[0], xs[-1])
    # Density stated in the axis title area (out of the data), not a box over it.
    ax.set_title(f"density {density:.3f}  ({1 - density:.0%} silent)",
                 loc="left", color=TICK, fontsize=LEGEND_SIZE, pad=10)
    # tight_layout is incompatible with the shared-x gridspec panel; the manual
    # hspace already spaces the panels and _save trims with bbox_inches="tight".
    if signal is None:
        fig.tight_layout()
    return fig


# ============================================================================
# (c) SNN vs LSTM energy / operation bars
# ============================================================================
def plot_energy_comparison(
    metrics: dict,
    *,
    title: str = "Estimated compute cost: SNN vs LSTM (held-out test stream)",
) -> Figure:
    """SNN-vs-LSTM energy and operation-count bars, read from ``metrics.json``.

    Draws two panels from the Phase-7 energy proxy, showing BOTH accounting bases
    side by side (never just the flattering one, per the project's honesty rule):

      Left  : estimated energy in microjoules -- synaptic-op basis and
              count-everything basis, with the LSTM/SNN ratio over each group.
      Right : synaptic operations -- SNN accumulates (AC) vs LSTM multiply-
              accumulates (MAC), on both bases.

    Nothing is recomputed; every number comes from ``metrics["energy"]``.
    """
    energy = metrics["energy"]
    proxy = energy["energy_proxy"]
    ops = energy["op_counts"]

    # --- energy (uJ) on both bases ---
    syn = proxy["synaptic_op_basis"]
    cnt = proxy["count_everything_basis"]
    energy_groups = [
        ("synaptic-op\nbasis",
         syn["snn_energy_uJ"], syn["lstm_energy_uJ"],
         syn["energy_ratio_lstm_over_snn"]),
        ("count-everything\nbasis",
         cnt["snn_energy_pJ_approx"] / 1e6, cnt["lstm_energy_pJ_approx"] / 1e6,
         cnt["energy_ratio_lstm_over_snn"]),
    ]
    # --- operations on both bases ---
    op_groups = [
        ("synaptic-op\nbasis",
         ops["snn"]["total_ac_ops"], ops["lstm"]["total_mac_ops"],
         ops["synaptic_op_basis"]["lstm_over_snn"]),
        ("count-everything\nbasis",
         ops["count_everything_basis"]["snn_all_ops_approx"],
         ops["count_everything_basis"]["lstm_all_ops_approx"],
         ops["count_everything_basis"]["lstm_over_snn_approx"]),
    ]

    fig, (axL, axR) = _new_fig(1, 2, figsize=(13, 5.4))

    def _grouped(ax, groups, unit_fmt, ylabel, panel_title):
        x = np.arange(len(groups))
        w = 0.36
        snn_vals = [g[1] for g in groups]
        lstm_vals = [g[2] for g in groups]
        b1 = ax.bar(x - w / 2, snn_vals, w, color=SNN_COLOR, label="SNN",
                    edgecolor=BG, linewidth=0.5)
        b2 = ax.bar(x + w / 2, lstm_vals, w, color=LSTM_COLOR, label="LSTM",
                    edgecolor=BG, linewidth=0.5)
        top = max(lstm_vals)
        ax.set_ylim(0, top * 1.28)
        for bars in (b1, b2):
            for rect in bars:
                h = rect.get_height()
                ax.text(rect.get_x() + rect.get_width() / 2, h + top * 0.015,
                        unit_fmt(h), ha="center", va="bottom", color=FG,
                        fontsize=LEGEND_SIZE)
        # LSTM/SNN ratio annotation above each group. Kept in foreground ink
        # (a value, not a series) -- text wears text tokens, never a mark color.
        for i, g in enumerate(groups):
            ax.text(i, top * 1.18, f"{g[3]:.0f}x", ha="center", va="center",
                    color=FG, fontsize=13, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([g[0] for g in groups])
        ax.set_ylabel(ylabel)
        ax.set_title(panel_title)
        _legend(ax, loc="upper left")

    _grouped(axL, energy_groups,
             lambda v: f"{v:.3g}", "energy  (uJ, estimated)",
             "Estimated energy  (lower is better)")
    _grouped(axR, op_groups,
             lambda v: f"{v/1e6:.2f}M" if v >= 1e6 else f"{v/1e3:.0f}k",
             "synaptic operations", "Operations per test stream")

    # Honest framing: this is an estimate; both bases shown; the blue ratios are
    # LSTM-over-SNN (how many times more the dense baseline costs).
    fig.suptitle(title, color=FG)
    fig.text(0.5, -0.02,
             "ESTIMATE -- literature per-op costs (Horowitz 2014, 45 nm, 32-bit FP); "
             "arithmetic only, excludes memory movement. 'Nx' = LSTM cost / SNN cost.",
             ha="center", va="top", color=SIGNAL, fontsize=8)
    fig.tight_layout(rect=(0, 0.02, 1, 0.98))
    return fig


# ============================================================================
# (d) Predictions timeline (predictions vs ground truth)
# ============================================================================
def plot_predictions_timeline(
    ts,
    raw: np.ndarray,
    starts: np.ndarray,
    prob: np.ndarray,
    y: np.ndarray,
    *,
    window_len: int,
    default_threshold: float,
    tuned_threshold: float,
    anomaly_span=None,
    view_slice: slice | None = None,
    model_label: str = "SNN",
) -> Figure:
    """Per-window predictions vs ground truth over a test stream.

    Top    : the raw signal over the region, the true anomaly shaded, and each
             window's tuned-threshold prediction marked at the window centre
             (green = true positive, amber = false positive).
    Bottom : each window's P(anomaly) at the window centre, with the default and
             tuned thresholds drawn and the true anomaly shaded.

    All inputs are saved arrays (see ``load_prediction_arrays``); nothing here
    runs a model.
    """
    starts = np.asarray(starts)
    prob = np.asarray(prob)
    y = np.asarray(y)
    centers = starts + window_len // 2
    center_x = np.asarray(ts)[centers]

    pred = prob >= tuned_threshold
    tp_mask = pred & (y == 1)
    fp_mask = pred & (y == 0)

    fig, (axT, axB) = _new_fig(
        2, 1, figsize=(14, 8.4), sharex=True,
        gridspec_kw={"height_ratios": [2, 1.4], "hspace": 0.34})

    view = view_slice if view_slice is not None else slice(0, len(raw))

    # --- top: signal + true anomaly + predicted-positive markers ---
    axT.plot(np.asarray(ts)[view], np.asarray(raw)[view], color=SIGNAL, lw=LINE_W,
             label="telemetry (test region)")
    if anomaly_span is not None:
        axT.axvspan(np.asarray(ts)[anomaly_span[0]], np.asarray(ts)[anomaly_span[1]],
                    color=ANOM, alpha=0.18, label="true anomaly")
    ymax = float(np.asarray(raw)[view].max())
    # TP and FP differ by SHAPE as well as color (filled triangle vs cross) so
    # they stay distinguishable under red-green color-vision deficiency, where
    # green (#3fb950) and amber (#f0883e) are close (validated: protan dE ~7.7).
    axT.scatter(center_x[tp_mask], np.full(int(tp_mask.sum()), ymax * 1.02),
                marker="v", s=MARK_S, color=TP, edgecolors=FIG_BG, linewidths=0.6,
                zorder=5, label="predicted - true positive")
    axT.scatter(center_x[fp_mask], np.full(int(fp_mask.sum()), ymax * 1.02),
                marker="x", s=MARK_S, linewidths=2.4, color=OFF, zorder=5,
                label="predicted - false positive")
    axT.tick_params(labelbottom=False)   # shared x -> labels only on bottom panel
    axT.set_ylabel("CPU %")
    axT.set_title(f"{model_label} predictions vs ground truth  "
                  f"(tuned threshold theta = {tuned_threshold:.3f})", loc="left",
                  pad=12)
    _legend(axT, above=True, ncol=2)

    # --- bottom: per-window probability + thresholds ---
    if anomaly_span is not None:
        axB.axvspan(np.asarray(ts)[anomaly_span[0]], np.asarray(ts)[anomaly_span[1]],
                    color=ANOM, alpha=0.18)
    axB.plot(center_x, prob, color=ON, lw=LINE_W, marker="o", ms=5,
             markeredgecolor=FIG_BG, markeredgewidth=0.5,
             label="per-window P(anomaly)")
    axB.axhline(default_threshold, color=DEFAULT_LINE, ls="--", lw=1.3,
                label=f"default theta = {default_threshold:.2f}")
    axB.axhline(tuned_threshold, color=TUNED_LINE, ls=":", lw=1.8,
                label=f"tuned theta = {tuned_threshold:.3f}")
    axB.set_ylim(-0.02, 1.08)
    axB.set_ylabel("P(anomaly)")
    axB.set_xlabel("time")
    _legend(axB, above=True, ncol=3)

    return fig


# ============================================================================
# Loaders -- read the SAVED artifacts the plots render from
# ============================================================================
def load_metrics(path: Path | None = None) -> dict:
    """Load the consolidated ``models/metrics.json`` (Phase 7.4)."""
    path = path or MODELS_DIR / "metrics.json"
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_prediction_arrays(model_key: str) -> dict:
    """Load the saved per-window predictions for a model (Phase 5.4 / 6.3)."""
    from src.analysis.evaluate import prediction_arrays_path

    path = prediction_arrays_path(model_key)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Generate it with "
            f"`python -m src.analysis.evaluate --model {model_key}`.")
    z = np.load(path)
    return {
        "starts": z["starts"],
        "prob": z["prob"],
        "y": z["y"],
        "default_threshold": float(z["default_threshold"]),
        "tuned_threshold": float(z["tuned_threshold"]),
    }


def anomaly_spans(y_point: np.ndarray, sl: slice | None = None):
    """Contiguous ``(lo, hi, label)`` spans where the point label == 1.

    ``sl`` restricts to a region (e.g. the test stream); labels are numbered W1,
    W2, ... in time order across the whole series.
    """
    y_point = np.asarray(y_point)
    full = np.where(y_point == 1)[0]
    # Number the spans over the WHOLE series so names are stable (W1, W2).
    spans_all = _contiguous(full)
    out = []
    for i, (lo, hi) in enumerate(spans_all):
        if sl is None or (lo >= (sl.start or 0) and hi < (sl.stop or len(y_point))):
            out.append((lo, hi, f"W{i + 1}"))
    return out


def _contiguous(idx: np.ndarray):
    """Split a sorted index array into contiguous ``(lo, hi)`` runs."""
    if len(idx) == 0:
        return []
    breaks = np.where(np.diff(idx) > 1)[0]
    starts = np.concatenate([[0], breaks + 1])
    ends = np.concatenate([breaks, [len(idx) - 1]])
    return [(int(idx[s]), int(idx[e])) for s, e in zip(starts, ends)]


# ============================================================================
# Demo / verification -- render one of each type from saved artifacts
# ============================================================================
def _demo() -> None:
    from src.data.dataset import SPLIT_IDX, WINDOW_LEN, load_series_values, normalize_series
    from src.data.labels import point_labels_for_series
    from src.encoding import primary_encode

    ASSETS_DIR.mkdir(exist_ok=True)
    outputs = []

    # Shared saved data.
    ts, raw = load_series_values()
    _, y_point = point_labels_for_series()
    metrics = load_metrics()

    # (a) raw telemetry with both anomaly regions + the train/test split.
    regions = anomaly_spans(y_point)  # W1, W2 over the whole series
    fig_a = plot_raw_telemetry(
        ts, raw, regions, split_index=SPLIT_IDX,
        title="NAB AWS CloudWatch CPU utilization  (labeled anomalies W1, W2)")
    outputs.append(("(a) raw telemetry",
                    _save(fig_a, ASSETS_DIR / "plot_raw_telemetry.png")))

    # (b) spike raster of the primary (delta ON/OFF) encoder over the W2 onset
    #     region: baseline (quiet) -> level-shift onset (burst). Deterministic,
    #     leakage-free encoding of the saved normalized signal.
    _, _, norm, _ = normalize_series()
    lo, hi = 2760, 2980
    spikes = primary_encode(norm[lo:hi])            # (T, 2) int8, ON/OFF
    w2 = [s for s in regions if s[2] == "W2"][0]
    fig_b = plot_spike_raster(
        spikes, signal=norm[lo:hi], start_index=lo,
        channel_labels=("ON (rise)", "OFF (fall)"),
        anomaly_span=(w2[0], w2[1]),
        title="Delta spike raster: event-driven ON/OFF encoding over the W2 region")
    outputs.append(("(b) spike raster",
                    _save(fig_b, ASSETS_DIR / "plot_spike_raster.png")))

    # (c) energy / operation bars from metrics.json.
    fig_c = plot_energy_comparison(metrics)
    outputs.append(("(c) energy bars",
                    _save(fig_c, ASSETS_DIR / "plot_energy_comparison.png")))

    # (d) predictions timeline for the SNN from the saved prediction arrays.
    arr = load_prediction_arrays("snn")
    test_spans = anomaly_spans(y_point, sl=slice(SPLIT_IDX, len(raw)))
    span = (test_spans[0][0], test_spans[0][1]) if test_spans else None
    fig_d = plot_predictions_timeline(
        ts, raw, arr["starts"], arr["prob"], arr["y"],
        window_len=WINDOW_LEN,
        default_threshold=arr["default_threshold"],
        tuned_threshold=arr["tuned_threshold"],
        anomaly_span=span, view_slice=slice(SPLIT_IDX, len(raw)),
        model_label="SNN")
    outputs.append(("(d) predictions timeline",
                    _save(fig_d, ASSETS_DIR / "plot_predictions_timeline.png")))

    print("=== 8.1 Visualization library -- rendered from saved artifacts ===")
    print(f"palette          : dark-technical (bg {BG}, fg {FG}) -- matches existing assets")
    print("sources          : data/raw CSV, models/metrics.json, "
          "models/snn_test_predictions.npz")
    print()
    for name, path in outputs:
        print(f"  {name:28s} -> {path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    _demo()
