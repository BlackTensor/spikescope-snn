"""Spike encoding package -- primary encoder decision (Phase 3.4).

================================================================================
PRIMARY ENCODER = DELTA (ON/OFF), theta = 1.5 z.   [LOCKED in 3.4]
================================================================================

Why delta over rate
-------------------
1. It IS the project thesis. SpikeScope's headline is an *event-driven* detector
   that stays computationally silent during normal operation and only fires on
   change -> low spike count -> low estimated energy. Delta encoding produces
   exactly that sparse, change-triggered spike stream. Rate encoding is dense by
   construction (it fires in proportion to level, at every step), which would
   inflate the SNN's input activity and erase the one number this whole project
   exists to report. There is no energy story with a rate front-end.
2. Deterministic + leakage-free. Delta uses a fixed threshold in z-units (no data
   fitting, no randomness). Rate is stochastic (Bernoulli draws) and would inject
   seed-dependent noise into training and evaluation.
3. Onset detection is the operationally valuable signal for a streaming monitor.
   Delta fires a burst at the anomaly's edge -- an early alert -- which is what a
   real telemetry watchdog wants, more than a late confirmation mid-anomaly.

The honest trade-off (documented, to be reported -- not hidden)
--------------------------------------------------------------
Delta encodes *change*, not *level*, so it goes quiet on a flat plateau AFTER a
level shift (see 3.3: W2's depressed plateau -> delta near-silent, rate dense).
Concretely, a window lying fully inside a sustained anomaly plateau (all points
anomalous but stationary) yields almost no delta spikes; with independent
windows (no cross-window memory) the SNN can see near-silence there and call it
normal -> a false negative. Delta's recall cost is therefore concentrated on
plateau-INTERIOR windows, while it stays strong at onset/offset EDGES. This is
the accepted price of the event-driven design; we commit to watching test recall
in Phases 5-6 and reporting it as-is in metrics.json rather than papering over it.

Rate encoding is retained only as the comparison baseline for 3.3 / the energy
analysis (Phase 7), never as the SNN's front-end.
"""

from __future__ import annotations

import numpy as np

from src.encoding.delta import DELTA_THRESHOLD, delta_encode, spike_rate
from src.encoding.rate import RATE_Z_SAT, rate_encode

# Locked primary-encoder identity (imported by the SNN pipeline downstream).
PRIMARY_ENCODER = "delta"
PRIMARY_POLARITY = "onoff"
PRIMARY_THRESHOLD = DELTA_THRESHOLD  # 1.5 z


def primary_encode(x: np.ndarray) -> np.ndarray:
    """Encode with the locked primary encoder (delta, ON/OFF, theta=1.5).

    Single entry point so downstream code (SNN training, live demo) never
    hard-codes the encoder choice. Input (..., T) -> int8 (..., T, 2).
    """
    return delta_encode(x, PRIMARY_THRESHOLD, PRIMARY_POLARITY)


def spike_density_report() -> dict:
    """Average spike density of the PRIMARY encoder over the real dataset.

    Density = mean spikes per (timestep x channel), i.e. the fraction of raster
    slots that fire (0 = silent, 1 = every slot). This is the sparsity figure the
    Phase 7 energy analysis builds on. Reported over the model-input windows
    (train / test) and over each contiguous region of the raw stream, with rate
    alongside for context. Returns a dict of the numbers.
    """
    from src.data.dataset import SPLIT_IDX, build_windowed_dataset, normalize_series

    train_ws, test_ws, _, _ = build_windowed_dataset()
    _, _, norm, _ = normalize_series()
    n = norm.shape[0]

    def dens(arr_spikes) -> float:
        return spike_rate(arr_spikes)

    report: dict = {"encoder": PRIMARY_ENCODER, "polarity": PRIMARY_POLARITY,
                    "threshold": PRIMARY_THRESHOLD, "z_sat_rate": RATE_Z_SAT}

    # Over the actual model-input windows (what the SNN will consume).
    for name, ws in (("train_windows", train_ws), ("test_windows", test_ws)):
        report[f"delta_{name}"] = dens(primary_encode(ws.X))
        report[f"rate_{name}"] = dens(rate_encode(ws.X, RATE_Z_SAT, "onoff"))
    all_X = np.concatenate([train_ws.X, test_ws.X], axis=0)
    report["delta_all_windows"] = dens(primary_encode(all_X))
    report["rate_all_windows"] = dens(rate_encode(all_X, RATE_Z_SAT, "onoff"))

    # Over each contiguous stream region (encoder streams across it, no windowing).
    for name, sl in (("train_stream", slice(0, SPLIT_IDX)),
                     ("test_stream", slice(SPLIT_IDX, n))):
        report[f"delta_{name}"] = dens(primary_encode(norm[sl]))
        report[f"rate_{name}"] = dens(rate_encode(norm[sl], RATE_Z_SAT, "onoff"))

    return report


def main() -> None:
    r = spike_density_report()
    print("=== 3.4 Primary encoder decision + average spike density ===")
    print(f"PRIMARY ENCODER   : {r['encoder']}  (polarity={r['polarity']}, "
          f"theta={r['threshold']} z)   [LOCKED]")
    print("Rationale         : event-driven sparsity IS the project thesis; "
          "deterministic + leakage-free; onset detection is the valuable signal.")
    print("Trade-off (noted) : delta goes quiet on flat post-shift plateaus -> "
          "recall risk on plateau-interior windows; to be reported honestly.")
    print()
    print("Average spike density (mean spikes per timestep x channel):")
    print("  scope           |  delta (PRIMARY) |  rate (baseline)")
    print("  ----------------+------------------+-----------------")
    rows = [
        ("all windows", "delta_all_windows", "rate_all_windows"),
        ("train windows", "delta_train_windows", "rate_train_windows"),
        ("test windows", "delta_test_windows", "rate_test_windows"),
        ("train stream", "delta_train_stream", "rate_train_stream"),
        ("test stream", "delta_test_stream", "rate_test_stream"),
    ]
    for label, dk, rk in rows:
        print(f"  {label:15s} |      {r[dk]:7.3f}     |     {r[rk]:7.3f}")
    print()
    head = r["delta_all_windows"]
    print(f"HEADLINE sparsity : primary delta fires {head:.1%} of raster slots "
          f"on average across all windows")
    print(f"                    -> ~{1 - head:.1%} of input slots are silent "
          "(the energy budget the SNN inherits). Feeds Phase 7.")


if __name__ == "__main__":
    main()
