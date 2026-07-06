"""Delta (change-based) spike encoder -- the event-driven core of SpikeScope.

The whole energy premise of the project lives here: instead of feeding a dense
value at every timestep, we emit a *spike only when the signal changes beyond a
threshold*. During a flat (even if noisy-but-stationary) stretch the encoder is
nearly silent; a real level-shift produces a burst of events. That silence is
what later lets the SNN skip computation.

--------------------------------------------------------------------------------
Threshold choice / logic
--------------------------------------------------------------------------------
* **Fixed** threshold (not adaptive). A fixed threshold keeps the encoder
  stateless-across-runs, deterministic, and free of any train/test leakage (an
  adaptive threshold that tracks running signal statistics would smuggle
  test-region information into the encoding). The threshold *value* is a
  hyper-parameter, chosen once from the TRAIN region only (see below).
* **Units = z-score.** The signal is already z-scored in 2.1, so a delta is a
  change measured in standard deviations of the *train* distribution. A
  threshold of ``theta = 1.5`` therefore means "fire when the signal has moved
  ~1.5 train-std away from what the encoder last acknowledged" -- an
  interpretable, dataset-independent knob.
* **Level-crossing accumulator (delta modulation), not raw consecutive diff.**
  This CPU series is jittery point-to-point (train median |x_t - x_{t-1}| ~ 1.2
  z), so a plain consecutive-difference threshold cannot separate normal jitter
  from anomaly onset -- they overlap. Instead we keep a running reference
  ``ref`` and compare ``x_t - ref``; on a spike, ``ref`` moves ONE ``theta``
  toward the signal. Because ``ref`` can only move +/-theta per step, it acts as
  a slew-rate limiter: zero-mean noise pushes it up and down and largely
  cancels, while a *sustained directional* change (an anomaly) makes it fall
  behind and fire. This is the classic delta-modulation / level-crossing ADC
  algorithm used in neuromorphic sensing.

--------------------------------------------------------------------------------
Polarity
--------------------------------------------------------------------------------
Two channels, **ON / OFF** (``polarity="onoff"``, the default and primary mode):
a spike encodes the *direction* of change -- ON fires on a rise
(``x_t - ref >= +theta``), OFF fires on a fall (``x_t - ref <= -theta``). The
two are mutually exclusive at a step. Direction matters here: the anomalies are
asymmetric level-shifts (a jump up, later a return down), so preserving sign
gives the SNN strictly more information at negligible cost (one extra binary
channel). A magnitude-only single channel (``polarity="mag"``, spike on
``|x_t - ref| >= theta``) is provided for the encoder comparison in 3.3.

--------------------------------------------------------------------------------
Shapes
--------------------------------------------------------------------------------
Input  ``x`` : (..., T)          -- any leading batch dims, T = time axis last.
Output       : (..., T, C)       -- C = 2 for "onoff" (ch0=ON, ch1=OFF),
                                    C = 1 for "mag". Dtype int8, values {0,1}.
The first timestep never spikes (``ref`` is initialized to ``x[..., 0]``; there
is no prior reference to cross).

    python -m src.encoding.delta      # threshold sweep + verification on real windows
"""

from __future__ import annotations

import numpy as np

# Primary threshold, in z-score units. Chosen from the train-region sweep in
# main() below: theta = 1.5 keeps normal windows sparse while still firing
# strongly on the anomaly onset/offset (best normal-vs-anomaly contrast without
# going fully silent on normals). Locked in 3.4; overridable per call.
DELTA_THRESHOLD = 1.5


def delta_encode(
    x: np.ndarray,
    threshold: float = DELTA_THRESHOLD,
    polarity: str = "onoff",
) -> np.ndarray:
    """Encode a (batched) time series into delta spikes.

    Level-crossing / delta modulation with single-step reference catch-up:
    for each step ``t >= 1``, compare ``x_t`` against a running reference
    ``ref`` (initialized to ``x_0``). If it has risen by >= ``threshold`` emit an
    ON spike; if it has fallen by >= ``threshold`` emit an OFF spike; move
    ``ref`` by one ``threshold`` toward the signal whenever a spike fires. A
    large jump is therefore spread over several steps (``ref`` catches up one
    ``theta`` at a time), bounding output to at most one spike per channel/step.

    Args:
        x: array of shape (..., T); time is the last axis. Assumed z-scored.
        threshold: crossing threshold in z-score units (> 0).
        polarity: "onoff" -> 2 channels [ON, OFF]; "mag" -> 1 channel |delta|.

    Returns:
        int8 array of shape (..., T, C); C = 2 ("onoff") or 1 ("mag").
    """
    if threshold <= 0:
        raise ValueError(f"threshold must be > 0, got {threshold}")
    if polarity not in ("onoff", "mag"):
        raise ValueError(f"polarity must be 'onoff' or 'mag', got {polarity!r}")

    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 0:
        raise ValueError("x must have at least a time axis")
    batch_shape = x.shape[:-1]
    T = x.shape[-1]
    x2 = x.reshape(-1, T)              # (B, T)
    B = x2.shape[0]

    on = np.zeros((B, T), dtype=np.int8)
    off = np.zeros((B, T), dtype=np.int8)
    ref = x2[:, 0].copy()             # reference starts at the first sample

    for t in range(1, T):
        diff = x2[:, t] - ref
        up = diff >= threshold
        dn = diff <= -threshold
        on[up, t] = 1
        off[dn, t] = 1
        # Single-step catch-up: nudge ref one theta toward the signal on a spike.
        ref = ref + threshold * (up.astype(np.float64) - dn.astype(np.float64))

    if polarity == "onoff":
        spikes = np.stack([on, off], axis=-1)          # (B, T, 2)
    else:  # "mag": either channel firing is a magnitude event
        mag = (on | off).astype(np.int8)
        spikes = mag[:, :, None]                        # (B, T, 1)

    C = spikes.shape[-1]
    return spikes.reshape(*batch_shape, T, C)


def spike_rate(spikes: np.ndarray) -> float:
    """Mean spikes per (timestep x channel) -- the density that feeds the energy
    story. 0.0 = fully silent, 1.0 = a spike at every slot."""
    return float(np.asarray(spikes).mean())


def _sweep_report() -> None:
    """Threshold sweep on real windows: normal vs anomaly spike contrast."""
    from src.data.dataset import build_windowed_dataset

    train_ws, test_ws, _, meta = build_windowed_dataset()
    Xtr, ytr = train_ws.X, train_ws.y                  # (n,24), (n,)
    pos = Xtr[ytr == 1]
    neg = Xtr[ytr == 0]

    print("=== 3.1 Delta encoder -- threshold sweep on TRAIN windows ===")
    print(f"train windows: {len(Xtr)}  (pos={len(pos)}, neg={len(neg)}),"
          f" win_len={meta['win_len']}")
    print()
    print("  theta | ON/OFF density  normal | anomaly | contrast(anom/normal)")
    print("  ------+----------------------------------------------------------")
    for theta in (0.5, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0):
        s_neg = spike_rate(delta_encode(neg, theta, "onoff"))
        s_pos = spike_rate(delta_encode(pos, theta, "onoff"))
        ratio = (s_pos / s_neg) if s_neg > 0 else float("inf")
        star = "  <- primary" if abs(theta - DELTA_THRESHOLD) < 1e-9 else ""
        print(f"  {theta:5.2f} |            {s_neg:6.3f} |  {s_pos:6.3f} |"
              f"  {ratio:5.2f}x{star}")


def main() -> None:
    from src.data.dataset import build_windowed_dataset

    _sweep_report()

    # --- Verify on real windows at the locked threshold -----------------------
    train_ws, _, _, _ = build_windowed_dataset()
    X, y = train_ws.X, train_ws.y

    onoff = delta_encode(X, DELTA_THRESHOLD, "onoff")
    mag = delta_encode(X, DELTA_THRESHOLD, "mag")

    print()
    print(f"=== Verification @ theta={DELTA_THRESHOLD} (polarity=onoff) ===")
    print(f"input  X shape   : {X.shape}  (n_windows, T)")
    print(f"onoff  shape     : {onoff.shape}  (n, T, 2=[ON,OFF])")
    print(f"mag    shape     : {mag.shape}  (n, T, 1)")
    print(f"dtype / values   : {onoff.dtype}, unique={np.unique(onoff).tolist()}")

    # Structural checks (assert loudly -- a broken encoder must not pass).
    assert onoff.shape == (X.shape[0], X.shape[1], 2)
    assert mag.shape == (X.shape[0], X.shape[1], 1)
    assert set(np.unique(onoff).tolist()) <= {0, 1}
    # ON and OFF are mutually exclusive at every step.
    assert not np.any((onoff[..., 0] == 1) & (onoff[..., 1] == 1)), \
        "ON and OFF fired at the same step"
    # First timestep never spikes (no prior reference).
    assert onoff[:, 0, :].sum() == 0, "spike at t=0 despite no prior reference"
    # "mag" channel == elementwise OR of ON/OFF.
    assert np.array_equal(mag[..., 0], (onoff[..., 0] | onoff[..., 1])), \
        "mag channel != ON|OFF"
    print("structural checks: PASS (binary, ON/OFF exclusive, silent t=0, "
          "mag==ON|OFF)")

    # A concrete anomaly window vs a concrete normal window.
    pos_i = int(np.argmax(y == 1))
    neg_i = int(np.argmax(y == 0))
    print()
    print("--- one anomaly window (y=1) ---")
    print(f"start idx        : {int(train_ws.starts[pos_i])}")
    print("signal (z)       : "
          + " ".join(f"{v:+.1f}" for v in X[pos_i]))
    print("ON  channel      : " + " ".join(str(int(v)) for v in onoff[pos_i, :, 0]))
    print("OFF channel      : " + " ".join(str(int(v)) for v in onoff[pos_i, :, 1]))
    print(f"spike density    : {spike_rate(onoff[pos_i]):.3f}")
    print()
    print("--- one normal window (y=0) ---")
    print(f"start idx        : {int(train_ws.starts[neg_i])}")
    print("signal (z)       : "
          + " ".join(f"{v:+.1f}" for v in X[neg_i]))
    print("ON  channel      : " + " ".join(str(int(v)) for v in onoff[neg_i, :, 0]))
    print("OFF channel      : " + " ".join(str(int(v)) for v in onoff[neg_i, :, 1]))
    print(f"spike density    : {spike_rate(onoff[neg_i]):.3f}")


if __name__ == "__main__":
    main()
