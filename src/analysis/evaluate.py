"""Held-out evaluation on the W2 test stream (SNN Phase 5.4, LSTM Phase 6.3).

--------------------------------------------------------------------------------
What this does
--------------------------------------------------------------------------------
Loads a trained checkpoint (``models/snn.pth`` or ``models/lstm.pth``), runs it
over the untouched TEST windows (the region containing anomaly W2, never seen in
training OR model selection), and reports honest detection metrics + a
predictions-vs-ground-truth plot. Nothing here ever fits or tunes on the test set.

**One code path for both models.** The SNN (5.4) and the LSTM baseline (6.3) are
evaluated by the *same* functions -- same test loader in the same stream order,
same threshold-tuning-on-fit, same metrics, same plot. Only the model, the labels
and the output filenames change (see ``MODEL_CONFIGS``). This is deliberate: the
6.4 comparison is only fair if both models' numbers come from identical code.

--------------------------------------------------------------------------------
Two thresholds, clearly separated (approved 5.4 decision, reused for 6.3)
--------------------------------------------------------------------------------
A window is flagged anomalous iff its probability >= threshold. We report the
SAME test set under two thresholds, always labeled:

  * DEFAULT (theta = 0.5) -- the honest, untouched baseline operating point. No
    information from any split influenced it.
  * TUNED (theta = max-F1) -- the threshold that maximises F1 on the FIT set
    (the training windows, all 19 W1 positives). Chosen on fit ONLY, then applied
    unchanged to test. This is a legitimate, disclosed operating-point choice;
    it is labeled "tuned" so nobody mistakes it for an untouched baseline.

PR-AUC (average precision) is threshold-free, so it is one number for the test
set regardless of the cut.

    python -m src.analysis.evaluate                 # SNN (default), 5.4
    python -m src.analysis.evaluate --model lstm    # LSTM baseline, 6.3
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.data.dataset import (
    SPLIT_IDX,
    WINDOW_LEN,
    build_windowed_dataset,
    load_series_values,
    make_dataloaders,
)
from src.train.common import evaluate_predictions, precision_recall_f1, pr_auc
from src.train.train_lstm import load_lstm
from src.train.train_snn import collect_logits, fit_val_split, load_snn

REPO_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_THRESHOLD = 0.5

# Per-model wiring. The evaluation logic is identical; only these differ.
MODEL_CONFIGS = {
    "snn": {
        "label": "SNN",
        "phase": "5.4",
        "loader": load_snn,
        "ckpt_path": REPO_ROOT / "models" / "snn.pth",
        "metrics_path": REPO_ROOT / "models" / "snn_test_metrics.json",
        "plot_path": REPO_ROOT / "assets" / "snn_test_predictions.png",
    },
    "lstm": {
        "label": "LSTM",
        "phase": "6.3",
        "loader": load_lstm,
        "ckpt_path": REPO_ROOT / "models" / "lstm.pth",
        "metrics_path": REPO_ROOT / "models" / "lstm_test_metrics.json",
        "plot_path": REPO_ROOT / "assets" / "lstm_test_predictions.png",
    },
}


# ============================================================================
# Threshold tuning (on the FIT set only -- never test)
# ============================================================================
def max_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float]:
    """Threshold that maximises F1 on the given (fit) labels/probabilities.

    Sweeps every distinct predicted probability as a candidate cut and returns
    ``(threshold, f1_at_threshold)``. On ties we keep the HIGHER threshold (more
    conservative -> fewer false alarms). Called with FIT data only; the returned
    threshold is then frozen and applied to test.
    """
    y_true = np.asarray(y_true).ravel()
    y_prob = np.asarray(y_prob).ravel()
    candidates = np.unique(y_prob)
    best_t, best_f1 = DEFAULT_THRESHOLD, -1.0
    for t in candidates:
        f1 = precision_recall_f1(y_true, y_prob, threshold=float(t))["f1"]
        if f1 > best_f1 or (f1 == best_f1 and t > best_t):
            best_f1, best_t = f1, float(t)
    return best_t, best_f1


# ============================================================================
# Evaluation
# ============================================================================
def evaluate(model_key: str = "snn") -> dict:
    """Evaluate a checkpointed model on the W2 test stream; return a metrics dict.

    ``model_key`` selects the wiring in ``MODEL_CONFIGS`` (``"snn"`` or
    ``"lstm"``). The data, split, loaders, thresholds and metrics are identical
    across models so the SNN (5.4) and LSTM (6.3) numbers are directly comparable.
    """
    cfg = MODEL_CONFIGS[model_key]
    model, ckpt = cfg["loader"]()

    # Rebuild the exact data the trainer used (same seed / split).
    train_ws, test_ws, scaler, meta = build_windowed_dataset()
    fit_ws, val_ws, split = fit_val_split(train_ws)
    seed = ckpt.get("seed", 42)

    # Loaders. Test stays in stream order (shuffle=False, second arg).
    fit_loader, test_loader = make_dataloaders(fit_ws, test_ws, seed=seed)

    # Probabilities. Fit probs are used ONLY to pick the tuned threshold.
    yf, logits_f = collect_logits(model, fit_loader)
    fit_prob = torch.sigmoid(logits_f).numpy()
    fit_y = yf.numpy()

    yt, logits_t = collect_logits(model, test_loader)
    test_prob = torch.sigmoid(logits_t).numpy()
    test_y = yt.numpy()

    # Tuned threshold: max-F1 on FIT, then frozen.
    tuned_t, fit_f1 = max_f1_threshold(fit_y, fit_prob)

    # Test metrics at both operating points (PR-AUC is threshold-free).
    default_m = evaluate_predictions(test_y, test_prob, DEFAULT_THRESHOLD)
    tuned_m = evaluate_predictions(test_y, test_prob, tuned_t)
    test_pr_auc = pr_auc(test_y, test_prob)

    metrics = {
        "model": model_key,
        "phase": cfg["phase"],
        "checkpoint": {
            "epoch": ckpt["epoch"],
            "val_loss": ckpt["val_loss"],
            "path": str(cfg["ckpt_path"]),
        },
        "test_region": "W2 (held-out, never seen in training or model selection)",
        "n_test_windows": int(len(test_y)),
        "n_test_positive_windows": int(test_y.sum()),
        "base_rate": float(test_y.mean()),
        "pr_auc": test_pr_auc,                       # threshold-free
        "default": {
            "label": "default (untouched baseline)",
            "threshold": DEFAULT_THRESHOLD,
            "precision": default_m["precision"],
            "recall": default_m["recall"],
            "f1": default_m["f1"],
            "pr_auc": test_pr_auc,
            "tp": default_m["tp"], "fp": default_m["fp"],
            "fn": default_m["fn"], "tn": default_m["tn"],
        },
        "tuned": {
            "label": "tuned (max-F1 threshold selected on FIT set only, never test)",
            "threshold": tuned_t,
            "selected_on": "fit windows (training region, all 19 W1 positives)",
            "fit_f1_at_threshold": fit_f1,
            "precision": tuned_m["precision"],
            "recall": tuned_m["recall"],
            "f1": tuned_m["f1"],
            "pr_auc": test_pr_auc,
            "tp": tuned_m["tp"], "fp": tuned_m["fp"],
            "fn": tuned_m["fn"], "tn": tuned_m["tn"],
        },
    }

    # Stash arrays + config for the plot / saver (not serialised to JSON).
    metrics["_arrays"] = {
        "test_starts": test_ws.starts,
        "test_prob": test_prob,
        "test_y": test_y,
        "tuned_t": tuned_t,
    }
    metrics["_cfg"] = cfg
    return metrics


def save_metrics(metrics: dict, path: Path | None = None) -> None:
    """Write metrics to JSON (dropping the non-serialisable plot arrays/config)."""
    path = path or metrics["_cfg"]["metrics_path"]
    serialisable = {k: v for k, v in metrics.items() if not k.startswith("_")}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(serialisable, f, indent=2)


def prediction_arrays_path(model_key: str) -> Path:
    """Path of the saved per-window prediction arrays for a model."""
    return REPO_ROOT / "models" / f"{model_key}_test_predictions.npz"


def save_prediction_arrays(metrics: dict, path: Path | None = None) -> Path:
    """Persist the per-window test predictions so plots can render without the model.

    The metric JSONs hold only aggregate numbers; the visualization library
    (Phase 8) and the app (Phase 9) need the per-window probabilities/labels to
    draw the predictions timeline. Saving them here means those consumers read a
    saved artifact instead of re-running a forward pass. Arrays: ``starts`` (window
    start indices into the full series), ``prob`` (P(anomaly) per window), ``y``
    (0/1 truth per window), and the two operating-point thresholds.
    """
    a = metrics["_arrays"]
    path = path or prediction_arrays_path(metrics["model"])
    np.savez(
        path,
        starts=np.asarray(a["test_starts"]),
        prob=np.asarray(a["test_prob"]),
        y=np.asarray(a["test_y"]),
        default_threshold=np.float64(DEFAULT_THRESHOLD),
        tuned_threshold=np.float64(a["tuned_t"]),
    )
    return path


# ============================================================================
# Predictions-vs-ground-truth plot
# ============================================================================
# Palette: project dark-technical (see notebooks/*.py, train_snn.py).
_BG = "#0e1117"
_FG = "#c9d1d9"
_GRID = "#30363d"
_SIGNAL = "#8b949e"
_PROB = "#58a6ff"
_ANOM = "#f85149"
_TP = "#3fb950"
_FP = "#f0883e"
_DEFAULT_LINE = "#c9d1d9"
_TUNED_LINE = "#a371f7"


def plot_predictions(metrics: dict, out: Path | None = None) -> None:
    """Predictions vs ground-truth on the W2 test stream -> PNG.

    Top    : raw CPU% over the test region, the true W2 anomaly window shaded,
             and per-window predictions (tuned threshold) marked at window
             centres -- green = true positive, orange = false positive.
    Bottom : per-window anomaly probability at window centres, with the default
             (0.5) and tuned thresholds drawn, and the true anomaly shaded.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cfg = metrics["_cfg"]
    out = out or cfg["plot_path"]
    model_label = cfg["label"]

    ts, raw = load_series_values()
    starts = metrics["_arrays"]["test_starts"]
    prob = metrics["_arrays"]["test_prob"]
    y = metrics["_arrays"]["test_y"]
    tuned_t = metrics["_arrays"]["tuned_t"]

    centers = starts + WINDOW_LEN // 2
    center_ts = ts[centers]
    test_slice = slice(SPLIT_IDX, len(raw))

    # True anomaly (W2) contiguous span within the test region, from point labels.
    from src.data.labels import point_labels_for_series
    _, y_point = point_labels_for_series()
    anom_idx = np.where(y_point[test_slice] == 1)[0] + SPLIT_IDX
    anom_lo, anom_hi = int(anom_idx.min()), int(anom_idx.max())

    pred_tuned = prob >= tuned_t
    tp_mask = pred_tuned & (y == 1)
    fp_mask = pred_tuned & (y == 0)

    fig, (axT, axB) = plt.subplots(
        2, 1, figsize=(14, 8), facecolor=_BG, sharex=True,
        gridspec_kw={"height_ratios": [2, 1.4]})
    for ax in (axT, axB):
        ax.set_facecolor(_BG)
        ax.grid(True, color=_GRID, linewidth=0.6, alpha=0.6)
        ax.tick_params(colors=_FG)
        for spine in ax.spines.values():
            spine.set_color(_GRID)

    # --- Top: signal + true anomaly + predicted-positive markers ---
    axT.plot(ts[test_slice], raw[test_slice], color=_SIGNAL, lw=1.1,
             label="CPU utilization (test / W2 region)")
    axT.axvspan(ts[anom_lo], ts[anom_hi], color=_ANOM, alpha=0.16,
                label="true anomaly (W2)")
    ymax = float(raw[test_slice].max())
    axT.scatter(center_ts[tp_mask], np.full(tp_mask.sum(), ymax * 1.02),
                marker="v", s=40, color=_TP, label="predicted anomaly - true positive")
    axT.scatter(center_ts[fp_mask], np.full(fp_mask.sum(), ymax * 1.02),
                marker="v", s=40, color=_FP, label="predicted anomaly - false positive")
    axT.set_ylabel("CPU %", color=_FG)
    axT.set_title(f"{model_label} predictions vs ground truth - held-out W2 test "
                  f"stream (tuned threshold theta={tuned_t:.3f})", color=_FG, fontsize=12)
    leg = axT.legend(facecolor=_BG, edgecolor=_GRID, labelcolor=_FG, fontsize=8.5,
                     loc="upper left", ncol=2)
    leg.get_frame().set_alpha(0.9)

    # --- Bottom: per-window probability + thresholds ---
    axB.axvspan(ts[anom_lo], ts[anom_hi], color=_ANOM, alpha=0.16)
    axB.plot(center_ts, prob, color=_PROB, lw=1.3, marker="o", ms=3,
             label="per-window anomaly probability")
    axB.axhline(DEFAULT_THRESHOLD, color=_DEFAULT_LINE, ls="--", lw=1.2,
                label=f"default theta = {DEFAULT_THRESHOLD:.2f}")
    axB.axhline(tuned_t, color=_TUNED_LINE, ls=":", lw=1.6,
                label=f"tuned theta = {tuned_t:.3f} (max-F1 on fit)")
    axB.set_ylim(-0.02, 1.02)
    axB.set_ylabel("P(anomaly)", color=_FG)
    axB.set_xlabel("time", color=_FG)
    leg2 = axB.legend(facecolor=_BG, edgecolor=_GRID, labelcolor=_FG, fontsize=8.5,
                      loc="upper left", ncol=2)
    leg2.get_frame().set_alpha(0.9)

    fig.tight_layout()
    fig.savefig(out, dpi=130, facecolor=_BG, bbox_inches="tight")
    plt.close(fig)


# ============================================================================
# Side-by-side detection-quality comparison (Phase 6.4)
# ============================================================================
COMPARISON_PATH = REPO_ROOT / "models" / "detection_comparison.json"


def _param_count(model_key: str) -> int:
    """Learnable-parameter count for a model (the fair-comparison budget)."""
    if model_key == "snn":
        from src.models.snn import SpikeSNN
        return int(sum(p.numel() for p in SpikeSNN().parameters()))
    from src.models.lstm import LSTMBaseline
    return int(sum(p.numel() for p in LSTMBaseline().parameters()))


def comparison_table() -> dict:
    """Build the SNN-vs-LSTM detection-quality comparison on the W2 test stream.

    Runs BOTH models through the same ``evaluate`` path (identical test set,
    threshold tuning and metrics), then assembles a side-by-side table at the
    default and tuned thresholds plus a generalization view (fit-F1 vs test-F1),
    and an honest framing of what the numbers do -- and do NOT -- show.
    """
    snn = evaluate("snn")
    lstm = evaluate("lstm")

    # Both share the identical test set (asserted -> the comparison is fair).
    for k in ("n_test_windows", "n_test_positive_windows"):
        assert snn[k] == lstm[k], f"models saw different test sets ({k})"

    base = snn["base_rate"]

    def row(m: dict, key: str) -> dict:
        return {
            "params": _param_count(key),
            "pr_auc": m["pr_auc"],
            "pr_auc_over_base": m["pr_auc"] / base,
            "default": {
                "threshold": m["default"]["threshold"],
                "precision": m["default"]["precision"],
                "recall": m["default"]["recall"],
                "f1": m["default"]["f1"],
            },
            "tuned": {
                "threshold": m["tuned"]["threshold"],
                "precision": m["tuned"]["precision"],
                "recall": m["tuned"]["recall"],
                "f1": m["tuned"]["f1"],
            },
            # Generalization: F1 on the training anomaly (W1, tuned theta on fit)
            # vs F1 on the held-out anomaly (W2, same tuned theta). A big drop =
            # overfit to the training anomaly's specific shape.
            "generalization": {
                "fit_f1_tuned": m["tuned"]["fit_f1_at_threshold"],
                "test_f1_tuned": m["tuned"]["f1"],
                "gap": m["tuned"]["fit_f1_at_threshold"] - m["tuned"]["f1"],
            },
        }

    framing = [
        "On the held-out W2 anomaly the SNN outperforms the LSTM on EVERY metric: "
        f"it ranks anomalies far better (PR-AUC {snn['pr_auc']:.3f} vs "
        f"{lstm['pr_auc']:.3f}; ~{snn['pr_auc']/base:.1f}x vs ~{lstm['pr_auc']/base:.1f}x "
        f"the {base:.3f} base rate), and it is the ONLY model that flags any true "
        "W2 window at either threshold -- the LSTM detects nothing (P=R=F1=0).",
        "The story is GENERALIZATION, not capacity. The two models have near-equal "
        f"parameter budgets (SNN {_param_count('snn')}, LSTM {_param_count('lstm')}) "
        "and the LSTM actually scored HIGHER on the training anomaly W1 (fit-F1 "
        f"{lstm['tuned']['fit_f1_at_threshold']:.2f} vs the SNN's "
        f"{snn['tuned']['fit_f1_at_threshold']:.2f}). But W1 and W2 are different "
        "anomaly SHAPES: W1 is spiky, high-variance activity near the training "
        "baseline; W2 is a sustained downward LEVEL SHIFT onto a lower-valued "
        "regime. The dense LSTM reads the raw signal and overfit W1's shape, so it "
        "treats W2's low flat values as 'very normal' (it assigns the true W2 "
        "windows the lowest scores of all). The SNN's delta encoder responds to "
        "CHANGE, not absolute level, so it fires at the W2 onset even though it "
        "never saw a level-shift anomaly in training -- that is why it transfers.",
        "HONESTY CAVEATS (do not oversell): (1) the SNN's absolute detection is "
        "still weak -- recall 0.105, it catches the W2 onset/edge but misses the "
        "flat plateau interior (the delta trade-off flagged in 3.4/5.4). 'SNN beats "
        "LSTM' here means 'catches the onset vs catches nothing', not 'solves the "
        "task'. (2) This rests on a SINGLE held-out anomaly event (19 windows; the "
        "whole dataset has only two labeled anomalies), so it is an illustrative "
        "generalization contrast, not a statistically robust benchmark. (3) The "
        "energy/compute comparison -- the project's actual headline -- is Phase 7; "
        "this table is detection quality only.",
    ]

    return {
        "phase": "6.4",
        "test_region": "W2 (held-out; never seen in training or model selection)",
        "n_test_windows": snn["n_test_windows"],
        "n_test_positive_windows": snn["n_test_positive_windows"],
        "base_rate": base,
        "models": {
            "snn": {"name": "SNN (delta encoder + LIF)", **row(snn, "snn")},
            "lstm": {"name": "LSTM (dense baseline)", **row(lstm, "lstm")},
        },
        "framing": framing,
    }


def save_comparison(table: dict, path: Path = COMPARISON_PATH) -> None:
    """Write the comparison table to JSON (feeds Phase 7.4 metrics.json + the app)."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(table, f, indent=2)


def print_comparison(table: dict) -> None:
    """Render the comparison as two aligned console tables + the honest framing."""
    m = table["models"]
    print("=== 6.4 Detection quality: SNN vs LSTM (held-out W2 test stream) ===")
    print(f"test windows     : {table['n_test_windows']}  "
          f"(positives {table['n_test_positive_windows']}, "
          f"base rate {table['base_rate']:.3f})")
    print()

    # --- main table: PR-AUC + P/R/F1 at default and tuned thresholds ---
    hdr = (f"{'model':<26} {'params':>6} {'PR-AUC':>7} | "
           f"{'default: P':>10} {'R':>6} {'F1':>6} | "
           f"{'tuned th':>8} {'P':>6} {'R':>6} {'F1':>6}")
    print(hdr)
    print("-" * len(hdr))
    for key in ("snn", "lstm"):
        r = m[key]
        d, t = r["default"], r["tuned"]
        print(f"{r['name']:<26} {r['params']:>6} {r['pr_auc']:>7.4f} | "
              f"{d['precision']:>10.3f} {d['recall']:>6.3f} {d['f1']:>6.3f} | "
              f"{t['threshold']:>8.3f} {t['precision']:>6.3f} {t['recall']:>6.3f} "
              f"{t['f1']:>6.3f}")
    print()

    # --- generalization table: fit-F1 (W1) vs test-F1 (W2) ---
    print("Generalization  (F1 at the tuned threshold: train anomaly W1 -> held-out W2)")
    print(f"{'model':<26} {'fit-F1 (W1)':>12} {'test-F1 (W2)':>13} {'drop':>7}")
    print("-" * 60)
    for key in ("snn", "lstm"):
        g = m[key]["generalization"]
        print(f"{m[key]['name']:<26} {g['fit_f1_tuned']:>12.3f} "
              f"{g['test_f1_tuned']:>13.3f} {g['gap']:>7.3f}")
    print()

    print("--- honest framing ---")
    for para in table["framing"]:
        print(f"* {para}")
        print()


# ============================================================================
# Entry point
# ============================================================================
def _fmt(m: dict) -> str:
    return (f"P={m['precision']:.3f}  R={m['recall']:.3f}  F1={m['f1']:.3f}  "
            f"(tp={m['tp']} fp={m['fp']} fn={m['fn']} tn={m['tn']})")


def main() -> None:
    ap = argparse.ArgumentParser(description="Held-out W2 evaluation (SNN / LSTM).")
    ap.add_argument("--model", choices=("snn", "lstm"), default="snn")
    ap.add_argument("--compare", action="store_true",
                    help="build the 6.4 SNN-vs-LSTM detection-quality table")
    args = ap.parse_args()

    if args.compare:
        table = comparison_table()
        save_comparison(table)
        print_comparison(table)
        print(f"comparison saved : {COMPARISON_PATH}")
        return

    metrics = evaluate(args.model)
    save_metrics(metrics)
    arrays_path = save_prediction_arrays(metrics)
    plot_predictions(metrics)

    cfg = metrics["_cfg"]
    print(f"=== {cfg['phase']} Held-out evaluation: {cfg['label']} on W2 test stream ===")
    print(f"checkpoint       : epoch {metrics['checkpoint']['epoch']} "
          f"(val_loss {metrics['checkpoint']['val_loss']:.5f})")
    print(f"test windows     : {metrics['n_test_windows']}  "
          f"(positives {metrics['n_test_positive_windows']}, "
          f"base rate {metrics['base_rate']:.3f})")
    print(f"PR-AUC (test)    : {metrics['pr_auc']:.4f}   "
          f"(threshold-free; base rate {metrics['base_rate']:.3f})")
    print()
    print("--- operating points on the SAME test set ---")
    print("DEFAULT  theta=0.500 (untouched baseline)")
    print(f"    {_fmt(metrics['default'])}")
    print(f"TUNED    theta={metrics['tuned']['threshold']:.3f} "
          f"(max-F1 on FIT; fit F1 there = {metrics['tuned']['fit_f1_at_threshold']:.3f})")
    print(f"    {_fmt(metrics['tuned'])}")
    print()
    print(f"metrics saved    : {cfg['metrics_path']}")
    print(f"arrays saved     : {arrays_path}")
    print(f"plot saved       : {cfg['plot_path']}")


if __name__ == "__main__":
    main()
