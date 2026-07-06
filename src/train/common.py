"""Shared training plumbing: seeding, imbalance-aware loss, and metrics.

--------------------------------------------------------------------------------
What lives here and why
--------------------------------------------------------------------------------
Both trainers (``train_snn.py``, ``train_lstm.py``) must use the *identical*
loss, metrics and seeding so the SNN-vs-LSTM comparison is fair. That shared
machinery is centralised here:

  * ``seed_everything``  -- one reproducible seed across python/numpy/torch.
  * the LOSS decision    -- weighted BCE (primary) + focal loss (alternative).
  * the METRICS          -- precision, recall, F1, PR-AUC, hand-implemented and
                            cross-checked against scikit-learn.

Everything is written so that every number the project later reports traces to
code you can read here, not to a black box. (scikit-learn is used only as an
independent *check* in the unit tests, never as the source of a reported
number.)

--------------------------------------------------------------------------------
The loss: WEIGHTED BCE is primary, focal loss is the documented alternative
--------------------------------------------------------------------------------
Phase 1 measured the class balance: 402 / 4032 points are anomalous == 9.97%,
a 9.03 : 1 negative-to-positive ratio. Raw BCE would let the model score ~90%
"accuracy" by always predicting normal, so the loss must compensate.

Two standard choices, and why we pick weighted BCE for THIS regime:

  Weighted BCE  -- ``BCEWithLogitsLoss(pos_weight = n_neg / n_pos)``.
      Scales the loss of the positive (anomaly) class up by the imbalance
      ratio, so a missed anomaly costs ~9x a false alarm. ONE hyper-parameter,
      with a principled default (the measured neg/pos ratio). Numerically
      stable (operates on the raw logit via log-sum-exp), which pairs directly
      with our readout that emits a single logit per window.

  Focal loss    -- ``-alpha (1-p_t)^gamma log p_t``  (Lin et al. 2017).
      Down-weights *easy* examples so training focuses on hard ones. It shines
      under EXTREME imbalance with an ocean of easy negatives (its origin is
      dense object detection at ~1000:1). It adds TWO coupled hyper-parameters
      (alpha, gamma) that need tuning.

Decision -> **weighted BCE**, because:
  1. Our imbalance is moderate (9:1, ~10% positive), not the extreme regime
     focal was designed for; a single pos_weight scalar fully covers it.
  2. The dataset is tiny (Phase 2: 224 train windows, only 19 positive). Tuning
     focal's alpha+gamma reliably on 19 positives is guesswork that risks
     fitting noise; pos_weight has nothing to guess.
  3. pos_weight is directly interpretable and keeps the reported story honest.
  4. It is the numerically-stable partner of our single-logit readout.

Focal loss is still implemented below (``focal_loss``) as a ready alternative:
if Phase 5.3 training stalls or recall collapses, it can be swapped in without
new plumbing. But weighted BCE is the LOCKED primary.

--------------------------------------------------------------------------------
The metrics: NOT raw accuracy
--------------------------------------------------------------------------------
Under 9:1 imbalance accuracy is meaningless (Phase 1.4), so we report
precision, recall, F1 at a decision threshold, plus PR-AUC (average precision)
which summarises the precision/recall trade-off across ALL thresholds and is
the standard threshold-free score for a rare positive class. All four are
hand-implemented here and verified two ways in ``main()``: against a small
example whose numbers are computed by hand in the comments, and against
scikit-learn on random data.

    python -m src.train.common      # unit tests: metrics vs hand + sklearn
"""

from __future__ import annotations

import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Project-wide seed. Matches SEED in src/data/dataset.py so the whole pipeline
# (data shuffling + weight init + any stochastic op) is reproducible end to end.
SEED = 42


# ============================================================================
# Seeding
# ============================================================================
def seed_everything(seed: int = SEED) -> None:
    """Seed python, numpy and torch (CPU) for reproducible runs.

    Called once at the top of every training script. We are CPU-only (no CUDA
    seeding needed). ``PYTHONHASHSEED`` is set for completeness so hash-based
    ordering is stable too.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ============================================================================
# Loss
# ============================================================================
def pos_weight_from_labels(y: "np.ndarray | torch.Tensor") -> torch.Tensor:
    """Compute ``pos_weight = n_neg / n_pos`` from a set of binary labels.

    This is the imbalance ratio the weighted-BCE loss uses to up-weight the
    rare anomaly class. On the Phase-2 train windows (19 positive of 224) this
    is (224-19)/19 ~= 10.8; on the raw points (Phase 1) it is 9.03. We compute
    it from whatever labels the trainer passes (train split only -- no leakage)
    rather than hard-coding a number.

    Returns a scalar float32 tensor, the form BCEWithLogitsLoss expects.
    """
    y_arr = y.detach().cpu().numpy() if isinstance(y, torch.Tensor) else np.asarray(y)
    n_pos = float((y_arr == 1).sum())
    n_neg = float((y_arr == 0).sum())
    if n_pos == 0:
        raise ValueError("pos_weight undefined: no positive labels present.")
    return torch.tensor(n_neg / n_pos, dtype=torch.float32)


def make_bce_loss(pos_weight: "float | torch.Tensor") -> nn.BCEWithLogitsLoss:
    """Build the PRIMARY loss: weighted binary cross-entropy on logits.

    ``BCEWithLogitsLoss`` combines a sigmoid + BCE in one numerically stable
    op (log-sum-exp internally), so the model outputs a raw logit and this loss
    handles the rest. ``pos_weight`` multiplies the loss contribution of the
    positive class by the imbalance ratio (see ``pos_weight_from_labels``).

    Targets are float {0., 1.} with the same shape as the logits.
    """
    if not isinstance(pos_weight, torch.Tensor):
        pos_weight = torch.tensor(float(pos_weight), dtype=torch.float32)
    return nn.BCEWithLogitsLoss(pos_weight=pos_weight)


def focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    alpha: float = 0.25,
    gamma: float = 2.0,
    reduction: str = "mean",
) -> torch.Tensor:
    """ALTERNATIVE loss: binary focal loss (Lin et al. 2017), on logits.

        FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    where ``p_t`` is the model's probability of the *true* class. The
    ``(1-p_t)^gamma`` factor down-weights well-classified (easy) examples so
    gradient focuses on hard ones; ``alpha`` additionally weights the positive
    class. Kept as a ready fallback (see module docstring) -- NOT the primary
    loss. Implemented from the definition rather than pulled from a library so
    it stays inspectable.

    ``logits`` and ``targets`` are the same shape; targets are float {0., 1.}.
    """
    # BCE per element, no reduction: -log(p_t) computed stably from logits.
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p = torch.sigmoid(logits)
    p_t = p * targets + (1.0 - p) * (1.0 - targets)          # prob of true class
    alpha_t = alpha * targets + (1.0 - alpha) * (1.0 - targets)
    loss = alpha_t * (1.0 - p_t) ** gamma * bce
    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    return loss


# ============================================================================
# Metrics (hand-implemented; cross-checked against scikit-learn in main())
# ============================================================================
def _as_1d_float(a: "np.ndarray | torch.Tensor | list") -> np.ndarray:
    """Coerce array-like / tensor -> flat float64 numpy array."""
    if isinstance(a, torch.Tensor):
        a = a.detach().cpu().numpy()
    return np.asarray(a, dtype=np.float64).ravel()


def confusion_counts(
    y_true: "np.ndarray | torch.Tensor | list",
    y_prob: "np.ndarray | torch.Tensor | list",
    threshold: float = 0.5,
) -> tuple[int, int, int, int]:
    """Confusion-matrix counts at a decision threshold.

    A point is predicted positive iff ``y_prob >= threshold``. Returns
    ``(tp, fp, fn, tn)`` as plain ints -- the raw ingredients of precision,
    recall and F1, exposed so callers/tests can inspect them directly.
    """
    yt = _as_1d_float(y_true)
    yp = _as_1d_float(y_prob)
    pred = yp >= threshold
    pos = yt == 1
    tp = int(np.sum(pred & pos))
    fp = int(np.sum(pred & ~pos))
    fn = int(np.sum(~pred & pos))
    tn = int(np.sum(~pred & ~pos))
    return tp, fp, fn, tn


def precision_recall_f1(
    y_true: "np.ndarray | torch.Tensor | list",
    y_prob: "np.ndarray | torch.Tensor | list",
    threshold: float = 0.5,
) -> dict[str, float]:
    """Precision, recall and F1 at a threshold, from the confusion counts.

        precision = tp / (tp + fp)     (of what we flagged, how much was real)
        recall    = tp / (tp + fn)     (of the real anomalies, how many we caught)
        f1        = 2*P*R / (P + R)     (harmonic mean)

    Degenerate cases are defined to 0.0 (no positive predictions -> precision 0;
    no actual positives -> recall 0; P+R == 0 -> F1 0) rather than raising or
    returning NaN, matching scikit-learn's ``zero_division=0`` convention.
    """
    tp, fp, fn, tn = confusion_counts(y_true, y_prob, threshold)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def pr_auc(
    y_true: "np.ndarray | torch.Tensor | list",
    y_prob: "np.ndarray | torch.Tensor | list",
) -> float:
    """PR-AUC as **average precision** (the sklearn definition).

    We rank all samples by score (descending) and sweep the threshold from high
    to low, one sample at a time. At each rank we have a running precision and
    recall; average precision is the precision-weighted sum of the recall
    increments::

        AP = sum_n (R_n - R_{n-1}) * P_n

    This is a step-wise (rectangular) area under the precision/recall curve. It
    is preferred over trapezoidal PR-AUC because it does not over-optimistically
    interpolate between operating points -- the honest choice for a rare class.

    Returns 0.0 if there are no positives (AP undefined). Assumes distinct
    scores for an unambiguous ranking; with exact ties the ordering is arbitrary
    (fine for continuous model probabilities).
    """
    yt = _as_1d_float(y_true)
    yp = _as_1d_float(y_prob)
    total_pos = float(np.sum(yt == 1))
    if total_pos == 0:
        return 0.0
    order = np.argsort(-yp, kind="mergesort")   # stable sort, scores descending
    yt_sorted = yt[order]
    tp_cum = np.cumsum(yt_sorted == 1)
    fp_cum = np.cumsum(yt_sorted == 0)
    precision = tp_cum / (tp_cum + fp_cum)
    recall = tp_cum / total_pos
    recall_prev = np.concatenate(([0.0], recall[:-1]))
    return float(np.sum((recall - recall_prev) * precision))


def evaluate_predictions(
    y_true: "np.ndarray | torch.Tensor | list",
    y_prob: "np.ndarray | torch.Tensor | list",
    threshold: float = 0.5,
) -> dict[str, float]:
    """One call -> the full metric bundle the trainers/eval report.

    Combines the threshold metrics (precision/recall/F1 + confusion counts) with
    threshold-free PR-AUC. This is the dict Phase 5.4 / 6.3 will save.
    """
    out = precision_recall_f1(y_true, y_prob, threshold)
    out["pr_auc"] = pr_auc(y_true, y_prob)
    out["threshold"] = float(threshold)
    return out


# ============================================================================
# Unit tests / verification (run: python -m src.train.common)
# ============================================================================
def main() -> None:
    from sklearn.metrics import (
        average_precision_score,
        f1_score,
        precision_score,
        recall_score,
    )

    seed_everything(SEED)
    print("=== 5.1 Training common: seeding, loss, metrics ===\n")

    # --- (0) seeding is reproducible ---------------------------------------
    seed_everything(123)
    a = torch.randn(3)
    seed_everything(123)
    b = torch.randn(3)
    assert torch.equal(a, b), "seed_everything did not make torch reproducible"
    print("--- (0) seeding ---")
    print("PASS: same seed -> identical torch draws.\n")

    # --- (1) HAND-CHECKED precision / recall / F1 --------------------------
    # 3 positives, 7 negatives. Predictions at threshold 0.5:
    #   idx : 0    1    2    3    4  5  6  7  8  9
    #   true: 1    1    1    0    0  0  0  0  0  0
    #   prob:.90  .80  .40  .70  .1 .1 .1 .1 .1 .1
    #   pred: 1    1    0    1    0  0  0  0  0  0
    # -> tp={0,1}=2, fn={2}=1, fp={3}=1, tn=6
    #    precision = 2/(2+1) = 2/3
    #    recall    = 2/(2+1) = 2/3
    #    f1        = 2*(2/3)*(2/3)/((2/3)+(2/3)) = 2/3
    y_true = [1, 1, 1, 0, 0, 0, 0, 0, 0, 0]
    y_prob = [.90, .80, .40, .70, .1, .1, .1, .1, .1, .1]
    tp, fp, fn, tn = confusion_counts(y_true, y_prob, threshold=0.5)
    m = precision_recall_f1(y_true, y_prob, threshold=0.5)
    print("--- (1) precision/recall/F1 vs hand-computed ---")
    print(f"counts   tp={tp} fp={fp} fn={fn} tn={tn}  (hand: 2 1 1 6)")
    print(f"precision={m['precision']:.4f}  recall={m['recall']:.4f}  f1={m['f1']:.4f}"
          f"   (hand: all 0.6667)")
    assert (tp, fp, fn, tn) == (2, 1, 1, 6), "confusion counts wrong"
    assert abs(m["precision"] - 2/3) < 1e-12
    assert abs(m["recall"] - 2/3) < 1e-12
    assert abs(m["f1"] - 2/3) < 1e-12
    # ...and agree with scikit-learn on the same example.
    pred = (np.asarray(y_prob) >= 0.5).astype(int)
    assert abs(m["precision"] - precision_score(y_true, pred, zero_division=0)) < 1e-12
    assert abs(m["recall"] - recall_score(y_true, pred, zero_division=0)) < 1e-12
    assert abs(m["f1"] - f1_score(y_true, pred, zero_division=0)) < 1e-12
    print("PASS: matches hand-computed values AND scikit-learn.\n")

    # --- (2) HAND-CHECKED PR-AUC (average precision) -----------------------
    # true =[1, 0, 1, 0], scores=[.9,.8,.7,.6], 2 positives.
    # Rank (desc): .9(TP) .8(FP) .7(TP) .6(FP)
    #   rank1: P=1/1=1.00, R=1/2=0.5   -> recall jumped 0->0.5, add 0.5*1.00 =0.5000
    #   rank2: P=1/2=0.50, R=0.5       -> no recall increment,  add 0
    #   rank3: P=2/3,      R=2/2=1.0   -> recall jumped 0.5->1.0, add 0.5*(2/3)=0.3333
    #   rank4: P=2/4,      R=1.0       -> no recall increment,  add 0
    #   AP = 0.5 + 0.3333... = 0.8333...
    yt = [1, 0, 1, 0]
    ys = [.9, .8, .7, .6]
    ap = pr_auc(yt, ys)
    print("--- (2) PR-AUC (average precision) vs hand-computed ---")
    print(f"pr_auc={ap:.6f}   (hand: 0.833333)")
    assert abs(ap - (0.5 + 0.5 * (2/3))) < 1e-12, "AP != hand value"
    assert abs(ap - average_precision_score(yt, ys)) < 1e-12, "AP != sklearn"
    print("PASS: matches hand-computed 0.8333 AND scikit-learn.\n")

    # --- (3) PR-AUC on RANDOM data agrees with sklearn (incl. edge shapes) --
    rng = np.random.default_rng(0)
    print("--- (3) PR-AUC vs sklearn on random data ---")
    for trial in range(5):
        n = rng.integers(20, 200)
        # imbalanced labels (~15% positive), distinct continuous scores
        yt = (rng.random(n) < 0.15).astype(int)
        if yt.sum() == 0:          # guarantee at least one positive
            yt[rng.integers(n)] = 1
        ys = rng.random(n) + np.arange(n) * 1e-9   # jitter -> distinct scores
        mine = pr_auc(yt, ys)
        ref = average_precision_score(yt, ys)
        print(f"trial {trial}: n={n:3d} pos={yt.sum():3d}  mine={mine:.6f} "
              f"sklearn={ref:.6f}  |diff|={abs(mine-ref):.2e}")
        assert abs(mine - ref) < 1e-9, "AP disagrees with sklearn"
    print("PASS: from-scratch PR-AUC matches sklearn across random trials.\n")

    # --- (4) degenerate cases are defined, not crashes ---------------------
    print("--- (4) degenerate cases ---")
    # no positive predictions -> precision 0, recall 0, f1 0
    m0 = precision_recall_f1([1, 0, 0], [0.1, 0.2, 0.3], threshold=0.5)
    assert m0["precision"] == 0.0 and m0["recall"] == 0.0 and m0["f1"] == 0.0
    # no actual positives -> pr_auc defined as 0.0 (not NaN/crash)
    assert pr_auc([0, 0, 0], [0.2, 0.8, 0.5]) == 0.0
    print("PASS: empty-prediction and no-positive cases handled (0.0, no crash).\n")

    # --- (5) LOSS: weighted BCE (primary) + focal (alternative) ------------
    print("--- (5) loss functions ---")
    # pos_weight from labels == n_neg / n_pos
    labels = torch.tensor([1., 1., 0., 0., 0., 0., 0., 0., 0., 0., 0.])  # 2 pos, 9 neg
    pw = pos_weight_from_labels(labels)
    assert abs(pw.item() - 9.0 / 2.0) < 1e-12, "pos_weight != n_neg/n_pos"
    print(f"pos_weight(2 pos, 9 neg) = {pw.item():.4f}  (expect 4.5)")

    logits = torch.tensor([2.0, -1.0, 0.5, -3.0])
    targets = torch.tensor([1.0, 0.0, 1.0, 0.0])

    # weighted BCE agrees with a manual pos_weighted BCE computation
    bce = make_bce_loss(pos_weight=3.0)
    got = bce(logits, targets).item()
    # manual: pos_weight only scales the positive term of each element's BCE
    p = torch.sigmoid(logits)
    manual = -(3.0 * targets * torch.log(p) + (1 - targets) * torch.log(1 - p)).mean().item()
    assert abs(got - manual) < 1e-6, "weighted BCE != manual formula"
    print(f"weighted BCE (pos_weight=3): {got:.6f}  (manual {manual:.6f})")

    # heavier pos_weight raises loss when a positive is under-predicted
    l1 = make_bce_loss(1.0)(logits, targets).item()
    l9 = make_bce_loss(9.0)(logits, targets).item()
    assert l9 > l1, "larger pos_weight should increase loss on missed positives"
    print(f"pos_weight 1 -> {l1:.4f}   pos_weight 9 -> {l9:.4f}  (heavier penalises misses)")

    # focal loss: sane, positive, and gamma>0 down-weights easy examples
    fl = focal_loss(logits, targets, alpha=0.25, gamma=2.0).item()
    assert fl > 0 and np.isfinite(fl)
    # gamma=0 reduces focal to alpha-weighted BCE (no focusing term)
    fl_g0 = focal_loss(logits, targets, alpha=0.25, gamma=0.0)
    bce_none = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    alpha_t = 0.25 * targets + 0.75 * (1 - targets)
    assert torch.allclose(fl_g0, (alpha_t * bce_none).mean()), "focal(gamma=0) != alpha-BCE"
    print(f"focal loss (a=0.25, g=2): {fl:.6f}   focal(g=0)==alpha-BCE check PASS")
    print("PASS: losses match their definitions.\n")

    print("ALL COMMON TESTS PASSED.")


if __name__ == "__main__":
    main()
