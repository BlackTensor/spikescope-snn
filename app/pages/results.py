"""Results & Visualizations (Page 2).

Detection quality (9.7) is wired to the real numbers in ``models/metrics.json``
-- read, never recomputed. The energy comparison (9.8) and visualization gallery
(9.9) are still placeholders.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

import nav
import theme

REPO_ROOT = Path(__file__).resolve().parents[2]
METRICS_PATH = REPO_ROOT / "models" / "metrics.json"

# Repo root on path so ``src.viz.plots`` (the Phase-8 figure library) resolves
# regardless of the CWD Streamlit is launched from.
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Model identity colours (shared with the plots / energy bars: SNN = green,
# LSTM = amber), so the same model reads the same colour across the whole app.
SNN_COLOR = theme.SNN
LSTM_COLOR = theme.OFF


def load_metrics() -> dict:
    """Load the consolidated metrics (single source of truth for the app)."""
    with open(METRICS_PATH, encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def _series_arrays():
    """Load the raw series, point labels and normalized signal (saved data)."""
    from src.data.dataset import load_series_values, normalize_series
    from src.data.labels import point_labels_for_series

    ts, raw = load_series_values()
    _, y_point = point_labels_for_series()
    _, _, norm, _ = normalize_series()
    return ts, raw, y_point, norm


@st.cache_data(show_spinner=False)
def _prediction_arrays(model_key: str) -> dict:
    """Load a model's saved per-window predictions (models/*_test_predictions.npz).

    Read directly (no torch / no model) -- these are the saved artifacts from
    Phase 5.4 / 6.3, exactly what the prediction-timeline plot renders from.
    """
    import numpy as np

    z = np.load(REPO_ROOT / "models" / f"{model_key}_test_predictions.npz")
    return {
        "starts": z["starts"],
        "prob": z["prob"],
        "y": z["y"],
        "default_threshold": float(z["default_threshold"]),
        "tuned_threshold": float(z["tuned_threshold"]),
    }


def _pr_auc_cell(r: dict) -> str:
    return (f'{r["pr_auc"]:.3f}'
            f'<span class="ss-sub">x{r["pr_auc_over_base_rate"]:.1f} base</span>')


def _detection_row(name: str, color: str, r: dict) -> str:
    d, t = r["default"], r["tuned"]
    return (
        "<tr>"
        f'<td style="color:{color};font-weight:650">{name}</td>'
        f'<td>{r["params"]}</td>'
        f"<td>{_pr_auc_cell(r)}</td>"
        f'<td class="ss-grpcol">{d["precision"]:.3f}</td>'
        f'<td>{d["recall"]:.3f}</td><td>{d["f1"]:.3f}</td>'
        f'<td class="ss-grpcol">{t["threshold"]:.3f}</td>'
        f'<td>{t["precision"]:.3f}</td><td>{t["recall"]:.3f}</td>'
        f'<td>{t["f1"]:.3f}</td>'
        "</tr>"
    )


def _detection_table_html(snn: dict, lstm: dict) -> str:
    return (
        '<table class="ss-table">'
        "<thead>"
        '<tr><th rowspan="2">Model</th><th rowspan="2">Params</th>'
        '<th rowspan="2">PR-AUC</th>'
        '<th class="ss-grp" colspan="3">Default (&theta; = 0.5)</th>'
        '<th class="ss-grp" colspan="4">Tuned (max-F1 on fit)</th></tr>'
        '<tr><th class="ss-grp">P</th><th>R</th><th>F1</th>'
        '<th class="ss-grp">&theta;</th><th>P</th><th>R</th><th>F1</th></tr>'
        "</thead><tbody>"
        + _detection_row("SNN", SNN_COLOR, snn)
        + _detection_row("LSTM", LSTM_COLOR, lstm)
        + "</tbody></table>"
    )


def _confusion_table_html(snn: dict, lstm: dict) -> str:
    def rows(r: dict, name: str, color: str) -> str:
        out = ""
        for op in ("default", "tuned"):
            c = r[op]
            out += (
                "<tr>"
                f'<td style="color:{color};font-weight:650">{name}</td>'
                f"<td>{op} (&theta;={c['threshold']:.3f})</td>"
                f'<td>{c["tp"]}</td><td>{c["fp"]}</td>'
                f'<td>{c["fn"]}</td><td>{c["tn"]}</td></tr>'
            )
        return out

    return (
        '<table class="ss-table">'
        "<thead><tr><th>Model</th><th>Operating point</th>"
        "<th>TP</th><th>FP</th><th>FN</th><th>TN</th></tr></thead><tbody>"
        + rows(snn, "SNN", SNN_COLOR)
        + rows(lstm, "LSTM", LSTM_COLOR)
        + "</tbody></table>"
    )


def _generalization_table_html(snn: dict, lstm: dict) -> str:
    def row(name: str, color: str, g: dict, collapse: bool) -> str:
        test_col = theme.ANOM if collapse else theme.FG
        drop_col = theme.ANOM if collapse else theme.FG_MUTED
        return (
            "<tr>"
            f'<td style="color:{color};font-weight:650">{name}</td>'
            f'<td>{g["fit_f1_tuned"]:.3f}</td>'
            f'<td style="color:{test_col}">{g["test_f1_tuned"]:.3f}</td>'
            f'<td style="color:{drop_col}">-{g["gap"]:.3f}</td></tr>'
        )

    return (
        '<table class="ss-table">'
        "<thead><tr><th>Model</th><th>fit-F1 (W1, train anomaly)</th>"
        "<th>test-F1 (W2, held-out)</th><th>drop</th></tr></thead><tbody>"
        + row("SNN", SNN_COLOR, snn["generalization"], collapse=False)
        + row("LSTM", LSTM_COLOR, lstm["generalization"], collapse=True)
        + "</tbody></table>"
    )


def _render_detection(m: dict) -> None:
    import streamlit as st

    det = m["detection"]
    snn, lstm = det["snn"], det["lstm"]
    framing = det["framing"]

    theme.lead(
        f"Held-out W2 test stream: {m['n_test_windows']} windows, "
        f"{m['n_test_positive_windows']} anomalous "
        f"({m['base_rate'] * 100:.1f}% base rate), never seen in training or "
        f"model selection. Every number below is read directly from "
        f"<code>models/metrics.json</code> -- not recomputed here."
    )

    theme.table(_detection_table_html(snn, lstm))
    theme.lead(framing[0])

    with st.expander("Confusion counts (TP / FP / FN / TN)"):
        theme.table(_confusion_table_html(snn, lstm))

    theme.subhead("Generalization: why the SNN wins")
    theme.table(_generalization_table_html(snn, lstm))
    theme.lead(framing[1])
    theme.note(framing[2], accent=theme.ANOM, title="How to read this")


def _sparsity_table_html(act: dict) -> str:
    layers = act["layers"]
    rows = ""
    for key, name in (("input", "input (delta encoder)"),
                      ("layer1", "LIF layer 1"),
                      ("layer2", "LIF layer 2")):
        s = layers[key]
        rows += (
            "<tr>"
            f'<td style="text-align:left">{name}</td>'
            f'<td>{s["total_spikes"]:,}</td>'
            f'<td>{s["density"] * 100:.1f}%</td>'
            f'<td>{s["sparsity"] * 100:.1f}%</td>'
            f'<td>{s["active_neuron_pct"]:.1f}%</td></tr>'
        )
    o = act["overall"]
    rows += (
        '<tr style="font-weight:650">'
        '<td style="text-align:left">overall (spiking stages)</td>'
        f'<td>{o["total_spikes"]:,}</td>'
        f'<td>{o["density"] * 100:.1f}%</td>'
        f'<td>{o["sparsity"] * 100:.1f}%</td>'
        "<td>-</td></tr>"
    )
    return (
        '<table class="ss-table">'
        "<thead><tr><th>Stage</th><th>Spikes</th><th>Density</th>"
        "<th>Sparsity (silent)</th><th>Active neurons</th></tr></thead>"
        f"<tbody>{rows}</tbody></table>"
    )


def _render_energy(m: dict) -> None:
    import matplotlib.pyplot as plt
    import streamlit as st

    from src.viz.plots import plot_energy_comparison

    e = m["energy"]
    proxy = e["energy_proxy"]
    ops = e["op_counts"]
    cost = e["per_op_cost_pJ"]
    act = e["snn_spike_activity"]

    syn = proxy["synaptic_op_basis"]
    cnt = proxy["count_everything_basis"]
    syn_e = syn["energy_ratio_lstm_over_snn"]
    cnt_e = cnt["energy_ratio_lstm_over_snn"]
    syn_o = syn["op_count_ratio_lstm_over_snn"]
    cnt_o = ops["count_everything_basis"]["lstm_over_snn_approx"]

    theme.lead(
        "Estimated compute cost of the two models on the same held-out W2 "
        "stream. Every number is read from <code>models/metrics.json</code>. "
        "This is an arithmetic estimate from literature-typical per-op costs, "
        "not a measured hardware result -- both accounting bases are shown side "
        "by side, and neither is quoted alone."
    )

    # Headline ratios -- BOTH bases, energy and operations, never only the big one.
    theme.stat_grid([
        (f"~{syn_e:.0f}x", "less energy - synaptic-op basis (standard method)",
         theme.SNN),
        (f"~{cnt_e:.0f}x", "less energy - count-everything basis (all arithmetic)",
         theme.SNN),
        (f"~{syn_o:.1f}x", "fewer operations - synaptic-op basis", theme.ON),
        (f"~{cnt_o:.1f}x", "fewer operations - count-everything basis", theme.ON),
    ])
    theme.note(
        f"Decomposition (synaptic-op basis): {syn['decomposition']}. "
        f"Absolute estimate over the test stream: SNN {syn['snn_energy_uJ']:.2f} "
        f"uJ vs LSTM {syn['lstm_energy_uJ']:.2f} uJ.",
        accent=theme.ON, title="How the headline breaks down",
    )

    # The Phase-8 figure: SNN vs LSTM bars, both bases, energy + operations.
    fig = plot_energy_comparison(m)
    st.pyplot(fig, width="stretch")
    plt.close(fig)

    # Sparsity / active-neuron %.
    theme.subhead("SNN sparsity and active neurons")
    o = act["overall"]
    theme.lead(
        f"On the test stream the trained SNN fires on {o['density'] * 100:.1f}% "
        f"of its spike slots -- about {o['sparsity'] * 100:.1f}% silent across "
        "the spiking stages. The sparsity is real but uneven: the delta encoder "
        "and first LIF layer are very sparse, while the second LIF layer is "
        "dense."
    )
    theme.table(_sparsity_table_html(act))

    # Caveats + citation, kept visible on the page (not just in the JSON).
    lis = "".join(f"<li>{c}</li>" for c in e["caveats"])
    st.markdown(
        f'<div class="ss-note" style="border-left:3px solid {theme.ANOM}">'
        f'<div class="ss-note-title">Estimate - not measured hardware</div>'
        f'<ul style="margin:0;padding-left:1.1rem;color:{theme.FG_MUTED};'
        f'font-size:0.9rem;line-height:1.6">{lis}</ul></div>',
        unsafe_allow_html=True,
    )
    theme.lead(
        f"Per-op costs used: accumulate (AC) {cost['E_AC']} pJ, multiply-"
        f"accumulate (MAC) {cost['E_MAC']} pJ ({cost['ratio_MAC_over_AC']:.1f}x "
        f"per op). Source: {cost['source']}."
    )


def _render_gallery() -> None:
    import matplotlib.pyplot as plt

    from src.data.dataset import SPLIT_IDX, WINDOW_LEN
    from src.encoding import primary_encode
    from src.viz.plots import (
        anomaly_spans,
        plot_predictions_timeline,
        plot_raw_telemetry,
        plot_spike_raster,
    )

    ts, raw, y_point, norm = _series_arrays()
    regions = anomaly_spans(y_point)  # W1, W2 over the whole series

    # (a) Raw telemetry with both anomaly regions + the train/test split.
    theme.subhead("Telemetry and labeled anomalies")
    theme.lead(
        "The full NAB AWS CloudWatch CPU series with both labeled anomaly "
        "windows (W1 in the train region, W2 in the held-out test region) and "
        "the chronological train/test split."
    )
    fig = plot_raw_telemetry(
        ts, raw, regions, split_index=SPLIT_IDX,
        title="NAB AWS CloudWatch CPU utilization  (labeled anomalies W1, W2)")
    st.pyplot(fig, width="stretch")
    plt.close(fig)

    # (b) Delta spike raster over the W2 region (deterministic, from saved signal).
    theme.subhead("Delta spike raster")
    theme.lead(
        "The event-driven ON/OFF delta encoding over the W2 region: near-silent "
        "on the stable baseline, bursting at the level-shift onset. This is the "
        "sparsity the energy story rests on."
    )
    lo, hi = 2760, 2980
    spikes = primary_encode(norm[lo:hi])              # (T, 2) int8, ON/OFF
    w2 = [s for s in regions if s[2] == "W2"][0]
    fig = plot_spike_raster(
        spikes, signal=norm[lo:hi], start_index=lo,
        channel_labels=("ON (rise)", "OFF (fall)"),
        anomaly_span=(w2[0], w2[1]),
        title="Delta spike raster: ON/OFF encoding over the W2 region")
    st.pyplot(fig, width="stretch")
    plt.close(fig)

    # (d) Prediction timeline from the saved per-window predictions (npz).
    theme.subhead("Prediction timeline")
    theme.lead(
        "Per-window anomaly probability vs ground truth on the held-out W2 "
        "stream, rendered from the saved predictions. The SNN fires at the onset "
        "then goes quiet across the plateau; the LSTM stays near zero throughout."
    )
    available = [k for k in ("snn", "lstm")
                 if (REPO_ROOT / "models" / f"{k}_test_predictions.npz").exists()]
    if not available:
        theme.note("Saved prediction arrays (models/*_test_predictions.npz) not "
                   "found -- run src/analysis/evaluate.py to generate them.")
        return
    choice = st.radio("Model", [k.upper() for k in available],
                      horizontal=True, key="gallery_model")
    arr = _prediction_arrays(choice.lower())
    test_spans = anomaly_spans(y_point, sl=slice(SPLIT_IDX, len(raw)))
    span = (test_spans[0][0], test_spans[0][1]) if test_spans else None
    fig = plot_predictions_timeline(
        ts, raw, arr["starts"], arr["prob"], arr["y"],
        window_len=WINDOW_LEN,
        default_threshold=arr["default_threshold"],
        tuned_threshold=arr["tuned_threshold"],
        anomaly_span=span, view_slice=slice(SPLIT_IDX, len(raw)),
        model_label=choice)
    st.pyplot(fig, width="stretch")
    plt.close(fig)


def render() -> None:
    """Render the Results & Visualizations page."""
    theme.apply_theme()

    theme.hero(
        title="Results & Visualizations",
        tagline="Detection quality and the energy story, drawn from real, "
                "reproducible numbers in models/metrics.json.",
        eyebrow="Page 2 — Results",
    )

    theme.section("Detection quality", eyebrow="SNN vs LSTM")
    if METRICS_PATH.exists():
        _render_detection(load_metrics())
    else:
        theme.placeholder("9.7", "models/metrics.json not found -- run the "
                          "analysis pipeline first (src/analysis/metrics.py).")

    theme.section("Energy comparison", eyebrow="Compute proxy")
    if METRICS_PATH.exists():
        _render_energy(load_metrics())
    else:
        theme.placeholder("9.8", "models/metrics.json not found -- run the "
                          "analysis pipeline first (src/analysis/metrics.py).")

    theme.section("Visualization gallery", eyebrow="Signals & spikes")
    if METRICS_PATH.exists():
        _render_gallery()
    else:
        theme.placeholder("9.9", "Saved artifacts not found -- run the pipeline "
                          "(src/analysis/evaluate.py, src/viz/plots.py) first.")

    # 9.10 -- explicit in-page nav back to Page 1 (mirrors the 9.6 forward CTA;
    # the sidebar nav also works). ``nav.HOME_PAGE`` is registered by app.py at
    # startup; guard for None so the page still renders if called standalone.
    theme.section("Home / Live Demo", eyebrow="Back to Page 1")
    theme.lead(
        "Watch the trained SNN run on live-streaming telemetry -- spikes firing "
        "and timestamped anomaly alerts -- on the Home / Live Demo page."
    )
    if nav.HOME_PAGE is not None:
        st.page_link(nav.HOME_PAGE, label="Back to Home / Live Demo",
                     width="stretch")

    theme.footer()
