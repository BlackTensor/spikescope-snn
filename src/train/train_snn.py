"""SNN training loop: fit/val split, early stopping, checkpoint best to snn.pth.

--------------------------------------------------------------------------------
What this does (Phase 5.2)
--------------------------------------------------------------------------------
Trains the from-scratch SpikeSNN (encoder -> LIF -> LIF -> readout) on the Phase-2
train windows with the imbalance-aware machinery from 5.1 (weighted BCE, the
P/R/F1/PR-AUC metrics), then checkpoints the best model to ``models/snn.pth``.

The held-out TEST stream (W2) is NOT touched here -- it is the untouched honest
metric reserved for 5.4. Model selection uses only a validation carve-out of the
train region.

--------------------------------------------------------------------------------
Validation split (approved Option C) and WHY it is unusual
--------------------------------------------------------------------------------
The train region contains exactly ONE anomaly cluster (W1), and it sits in the
MIDDLE (its 19 positive windows are ordinals 96-114 of 224). We proved (Phase 5.2
analysis) that any chronological *time-tail* validation slice of <=45% therefore
contains ZERO positives; positives only appear once val >= 50%, which would split
the sole anomaly and halve the fit set. And a normals-only val LOSS is minimised
by a perfectly silent model, so it cannot be used as a metric selector.

So the approved scheme is:

  * fit = the first 190 train windows  -> keeps ALL 19 W1 positives for learning.
  * val = the last 34 train windows by time (0 positives), MINUS the one window
    that overlaps the fit/val seam (dropped so no point is shared across the
    boundary -> no leakage) -> 33 clean, purely-normal validation windows.
  * Early stopping: val loss is an OVERFITTING TRIPWIRE, not a selector. We
    checkpoint the epoch with the lowest val loss, i.e. the point at which the
    model is calmest on unseen NORMAL telemetry before it starts false-firing.
  * Degeneracy guard: because a silent model also has low val loss, we only
    accept a checkpoint from an epoch whose FIT recall > 0. This forbids saving
    the trivial always-normal predictor even if its val loss is lowest.

This is the honest best available given a single central anomaly: all scarce
positives stay in training, chronology is respected, the silent-model trap is
blocked, and W2 remains a clean final test.

    python -m src.train.train_snn                 # train with defaults
    python -m src.train.train_snn --epochs 8      # short smoke run
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from src.data.dataset import (
    WindowSet,
    build_windowed_dataset,
    make_dataloaders,
)
from src.models.snn import SpikeSNN
from src.train.common import (
    SEED,
    evaluate_predictions,
    make_bce_loss,
    pos_weight_from_labels,
    seed_everything,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CKPT_PATH = REPO_ROOT / "models" / "snn.pth"
HISTORY_PATH = REPO_ROOT / "models" / "snn_history.json"
CURVES_PATH = REPO_ROOT / "assets" / "snn_training_curves.png"

# --- Training hyper-parameters (provisional; 5.3 confirms/tunes) -------------
VAL_FRAC = 0.15          # size of the chronological tail used for validation
EPOCHS = 120             # max epochs; early stopping usually ends it sooner
LR = 1e-2               # Adam learning rate (tiny net, ~641 params)
WEIGHT_DECAY = 0.0
PATIENCE = 20            # stop after this many epochs with no val-loss improvement
MIN_DELTA = 1e-4         # val loss must beat the best by this to count as improved
DECISION_THRESHOLD = 0.5  # probability cut for P/R/F1 logging + the recall guard


# ============================================================================
# Fit / validation split
# ============================================================================
def _subset(ws: WindowSet, idx: np.ndarray) -> WindowSet:
    """Select a subset of a WindowSet's windows by index array."""
    return WindowSet(
        X=ws.X[idx], y=ws.y[idx], y_point=ws.y_point[idx], starts=ws.starts[idx],
    )


def fit_val_split(
    train_ws: WindowSet, val_frac: float = VAL_FRAC,
) -> tuple[WindowSet, WindowSet, dict]:
    """Chronological fit/val carve-out of the train windows (approved Option C).

    val = the last ``round(val_frac * n)`` windows by time; fit = the rest. The
    single window straddling the fit/val boundary (the first val window, which
    shares 12 points with the last fit window under 50%-overlap stride) is
    DROPPED so the two sets share no raw points -> no leakage. All positives are
    in the middle of the train region and stay in fit.

    Returns (fit_ws, val_ws, info) where info records the split for the log /
    checkpoint and asserts the sets are point-disjoint.
    """
    n = len(train_ws)
    n_val_region = int(round(val_frac * n))
    seam = n - n_val_region                    # first window of the val region
    fit_idx = np.arange(0, seam)               # [0, seam)          -> fit
    val_idx = np.arange(seam + 1, n)           # (seam, n)          -> val, drops `seam`

    fit_ws = _subset(train_ws, fit_idx)
    val_ws = _subset(train_ws, val_idx)

    # No shared points across the boundary: fit's last point < val's first point.
    from src.data.dataset import WINDOW_LEN
    fit_pt_max = int((fit_ws.starts + WINDOW_LEN - 1).max())
    val_pt_min = int(val_ws.starts.min())
    assert fit_pt_max < val_pt_min, (
        f"fit/val overlap: fit reaches point {fit_pt_max}, val starts at {val_pt_min}"
    )

    info = {
        "val_frac": val_frac,
        "n_fit": len(fit_ws),
        "n_val": len(val_ws),
        "n_dropped_seam": 1,
        "fit_pos": int(fit_ws.y.sum()),
        "val_pos": int(val_ws.y.sum()),
        "fit_point_range": (int(fit_ws.starts.min()), fit_pt_max),
        "val_point_range": (val_pt_min, int((val_ws.starts + WINDOW_LEN - 1).max())),
        "dropped_window_start": int(train_ws.starts[seam]),
    }
    return fit_ws, val_ws, info


# ============================================================================
# Evaluation helpers
# ============================================================================
@torch.no_grad()
def collect_logits(model: SpikeSNN, loader) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the model over a loader, returning (labels, logits) as 1-D tensors."""
    model.eval()
    ys, logits = [], []
    for x, y in loader:
        logits.append(model(x))
        ys.append(y)
    return torch.cat(ys), torch.cat(logits)


# ============================================================================
# Training
# ============================================================================
def train(
    epochs: int = EPOCHS,
    lr: float = LR,
    patience: int = PATIENCE,
    val_frac: float = VAL_FRAC,
    seed: int = SEED,
    ckpt_path: Path = CKPT_PATH,
    verbose: bool = True,
) -> dict:
    """Train the SNN with early stopping and checkpoint the best model.

    Returns a history dict (per-epoch losses/metrics + the selected checkpoint
    summary). Best model (by the val-loss tripwire, subject to the fit-recall
    guard) is written to ``ckpt_path``.
    """
    seed_everything(seed)

    # --- data: build windows, carve fit/val, loaders ------------------------
    train_ws, test_ws, scaler, meta = build_windowed_dataset()
    fit_ws, val_ws, split = fit_val_split(train_ws, val_frac)
    # make_dataloaders shuffles the first arg, leaves the second in order.
    fit_loader, val_loader = make_dataloaders(fit_ws, val_ws, seed=seed)

    # --- loss: weighted BCE, pos_weight from FIT labels only (no leakage) ---
    pos_weight = pos_weight_from_labels(fit_ws.y)
    loss_fn = make_bce_loss(pos_weight)

    # --- model + optimizer --------------------------------------------------
    model = SpikeSNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    config = {
        "hidden1": model.fc1.out_features,
        "hidden2": model.fc2.out_features,
        "readout_decay": float(model.readout_decay.item()),
    }

    if verbose:
        print("=== 5.2 SNN training ===")
        print(f"fit windows   : {split['n_fit']}  (positives {split['fit_pos']})  "
              f"points {split['fit_point_range']}")
        print(f"val windows   : {split['n_val']}  (positives {split['val_pos']}, "
              f"normals-only tripwire)  points {split['val_point_range']}")
        print(f"dropped seam  : 1 window at start idx {split['dropped_window_start']} "
              f"(no point shared across fit/val)")
        print(f"pos_weight    : {pos_weight.item():.4f}  (fit n_neg/n_pos)")
        print(f"params        : {sum(p.numel() for p in model.parameters())}   "
              f"lr={lr}  epochs<= {epochs}  patience={patience}")
        print()
        print(f"{'epoch':>5} {'train_loss':>11} {'val_loss':>9} "
              f"{'fit_P':>6} {'fit_R':>6} {'fit_F1':>6} {'fit_PRAUC':>9} {'ckpt':>5}")

    history = {"train_loss": [], "val_loss": [], "fit_metrics": []}
    best_val = float("inf")
    best_epoch = -1
    epochs_since_improve = 0

    for epoch in range(1, epochs + 1):
        # --- train one epoch ------------------------------------------------
        model.train()
        run_loss, n_seen = 0.0, 0
        for x, y in fit_loader:
            optimizer.zero_grad()
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            optimizer.step()
            run_loss += loss.item() * x.size(0)
            n_seen += x.size(0)
        train_loss = run_loss / n_seen

        # --- evaluate: fit metrics (guard + logging) + val loss (tripwire) --
        yf, logits_f = collect_logits(model, fit_loader)
        fit_m = evaluate_predictions(
            yf.numpy(), torch.sigmoid(logits_f).numpy(), DECISION_THRESHOLD)
        yv, logits_v = collect_logits(model, val_loader)
        val_loss = loss_fn(logits_v, yv).item()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["fit_metrics"].append(fit_m)

        # --- early-stopping tripwire + degeneracy guard ---------------------
        eligible = fit_m["recall"] > 0.0          # not the silent predictor
        improved = eligible and (val_loss < best_val - MIN_DELTA)
        tag = ""
        if improved:
            best_val = val_loss
            best_epoch = epoch
            epochs_since_improve = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": config,
                    "epoch": epoch,
                    "val_loss": val_loss,
                    "train_loss": train_loss,
                    "fit_metrics": fit_m,
                    "pos_weight": float(pos_weight.item()),
                    "decision_threshold": DECISION_THRESHOLD,
                    "split": split,
                    "seed": seed,
                },
                ckpt_path,
            )
            tag = "save"
        else:
            epochs_since_improve += 1

        if verbose:
            print(f"{epoch:5d} {train_loss:11.5f} {val_loss:9.5f} "
                  f"{fit_m['precision']:6.3f} {fit_m['recall']:6.3f} "
                  f"{fit_m['f1']:6.3f} {fit_m['pr_auc']:9.3f} {tag:>5}")

        if epochs_since_improve >= patience:
            if verbose:
                print(f"\nEarly stop: no val-loss improvement for {patience} epochs.")
            break

    if best_epoch < 0:
        # No eligible epoch ever fired -> refuse to ship the silent model.
        raise RuntimeError(
            "no checkpoint saved: fit recall stayed 0 every epoch (silent model). "
            "Adjust lr / pos_weight / thresholds and retrain.")

    if verbose:
        print(f"\nBest checkpoint: epoch {best_epoch}, val_loss {best_val:.5f} "
              f"-> {ckpt_path}")

    history["best_epoch"] = best_epoch
    history["best_val_loss"] = best_val
    history["ckpt_path"] = str(ckpt_path)
    history["split"] = split
    return history


def load_snn(ckpt_path: Path = CKPT_PATH) -> tuple[SpikeSNN, dict]:
    """Rebuild the SNN from a checkpoint and load its weights (eval mode)."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = SpikeSNN(
        hidden1=ckpt["config"]["hidden1"],
        hidden2=ckpt["config"]["hidden2"],
        readout_decay=ckpt["config"]["readout_decay"],
    )
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt


# ============================================================================
# Curve logging (5.3): persist per-epoch history + plot loss/metric curves
# ============================================================================
def save_history(history: dict, path: Path = HISTORY_PATH) -> None:
    """Write the per-epoch training history to JSON (curves + selection info).

    Everything in ``history`` is already JSON-native (lists of floats and of
    metric dicts); tuples in ``split`` serialise to lists, which is fine for a
    log artifact. This is the raw record the 5.3 curves are drawn from.
    """
    with open(path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)


# Palette: matches the project's dark-technical plots (see notebooks/*.py).
_BG = "#0e1117"
_FG = "#c9d1d9"
_GRID = "#30363d"
_TRAIN = "#8b949e"    # train loss (muted)
_VAL = "#58a6ff"      # val loss (accent)
_BEST = "#f85149"     # best-epoch marker
_P = "#58a6ff"        # precision
_R = "#f0883e"        # recall
_F1 = "#3fb950"       # F1
_PR = "#a371f7"       # PR-AUC


def plot_training_curves(history: dict, out: Path = CURVES_PATH) -> None:
    """Plot loss curves (train/val) + fit-metric curves over epochs -> PNG.

    Left panel : train vs val loss per epoch, with the selected checkpoint
                 (val-loss minimum, subject to the recall guard) marked. Val is
                 the normals-only tripwire, so a *rising* val loss is the
                 overfitting signal early stopping watches for.
    Right panel: fit-set precision / recall / F1 / PR-AUC per epoch -- how
                 detection quality on the training anomaly (W1) evolves. These
                 are FIT metrics (val has no positives); honest test numbers on
                 W2 come in 5.4.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = np.arange(1, len(history["train_loss"]) + 1)
    best = history["best_epoch"]
    fm = history["fit_metrics"]

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(14, 5.2), facecolor=_BG)
    for ax in (axL, axR):
        ax.set_facecolor(_BG)
        ax.grid(True, color=_GRID, linewidth=0.6, alpha=0.7)
        ax.tick_params(colors=_FG)
        for spine in ax.spines.values():
            spine.set_color(_GRID)
        ax.set_xlabel("epoch", color=_FG)

    # --- Left: losses ---
    axL.plot(epochs, history["train_loss"], color=_TRAIN, lw=1.8, label="train loss (fit)")
    axL.plot(epochs, history["val_loss"], color=_VAL, lw=1.8, label="val loss (normals tripwire)")
    axL.axvline(best, color=_BEST, ls="--", lw=1.3, alpha=0.9,
                label=f"checkpoint (epoch {best})")
    axL.set_title("Loss curves", color=_FG, fontsize=12)
    axL.set_ylabel("weighted BCE loss", color=_FG)
    leg = axL.legend(facecolor=_BG, edgecolor=_GRID, labelcolor=_FG, fontsize=9)
    leg.get_frame().set_alpha(0.9)

    # --- Right: fit metrics ---
    for key, color, label in (("precision", _P, "precision"),
                              ("recall", _R, "recall"),
                              ("f1", _F1, "F1"),
                              ("pr_auc", _PR, "PR-AUC")):
        axR.plot(epochs, [m[key] for m in fm], color=color, lw=1.8, label=label)
    axR.axvline(best, color=_BEST, ls="--", lw=1.3, alpha=0.9)
    axR.set_ylim(-0.02, 1.02)
    axR.set_title("Fit-set detection metrics (W1)", color=_FG, fontsize=12)
    axR.set_ylabel("score", color=_FG)
    leg2 = axR.legend(facecolor=_BG, edgecolor=_GRID, labelcolor=_FG, fontsize=9)
    leg2.get_frame().set_alpha(0.9)

    fig.suptitle("SpikeScope SNN training (5.3)", color=_FG, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out, dpi=130, facecolor=_BG, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Train the SpikeScope SNN.")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--patience", type=int, default=PATIENCE)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    t0 = time.perf_counter()
    history = train(epochs=args.epochs, lr=args.lr, patience=args.patience,
                    seed=args.seed)
    elapsed = time.perf_counter() - t0
    n_epochs_run = len(history["train_loss"])

    # --- log curves: persist history + plot loss/metric curves (5.3) --------
    save_history(history)
    plot_training_curves(history)
    print("\n--- training summary (5.3) ---")
    print(f"epochs run       : {n_epochs_run}  (max {args.epochs}, "
          f"early-stopped {'yes' if n_epochs_run < args.epochs else 'no'})")
    print(f"wall time        : {elapsed:.1f}s CPU  ({elapsed / n_epochs_run:.2f}s/epoch)  "
          f"-- well under the 1h budget")
    print(f"history saved    : {HISTORY_PATH}")
    print(f"curves saved     : {CURVES_PATH}")

    # --- verify the checkpoint reloads and reproduces its logits ------------
    model, ckpt = load_snn()
    train_ws, test_ws, _, _ = build_windowed_dataset()
    fit_ws, val_ws, _ = fit_val_split(train_ws)
    _, val_loader = make_dataloaders(fit_ws, val_ws, seed=args.seed)
    yv, logits_v = collect_logits(model, val_loader)
    loss_fn = make_bce_loss(ckpt["pos_weight"])
    reloaded_val = loss_fn(logits_v, yv).item()
    print("\n--- checkpoint reload check ---")
    print(f"saved val_loss   : {ckpt['val_loss']:.5f}  (epoch {ckpt['epoch']})")
    print(f"reloaded val_loss: {reloaded_val:.5f}")
    assert abs(reloaded_val - ckpt["val_loss"]) < 1e-5, "reloaded model != saved"
    # Degeneracy guard held: the saved model actually fires on the fit set.
    assert ckpt["fit_metrics"]["recall"] > 0.0, "guard violated: silent model saved"
    print(f"fit recall @ ckpt: {ckpt['fit_metrics']['recall']:.3f}  (> 0, guard held)")
    print("PASS: checkpoint reloads and reproduces its validation loss.")


if __name__ == "__main__":
    main()
