"""Rate spike encoder -- the DENSE foil for the delta encoder (comparison).

Where the delta encoder (``src/encoding/delta.py``) fires on *change* and stays
silent during stationary stretches, the rate encoder fires on *level*: at every
timestep it emits a stochastic spike with probability proportional to the
signal's instantaneous magnitude. This is classic rate / Poisson coding. It is
the natural point of contrast for the energy story -- it keeps firing even when
nothing is happening, so it is dense by construction. We are not trying to make
it sparse; its density is exactly what the SNN's event-driven sparsity is
measured against later.

--------------------------------------------------------------------------------
Intensity -> firing probability
--------------------------------------------------------------------------------
The signal is z-scored (2.1). We turn a value ``z`` into a firing probability by
linear saturation at ``z_sat`` train-std:

    p = clip(|z| / z_sat, 0, 1)

``z_sat`` is a **fixed constant** (default 3.0), not fit to the data, so there is
no train/test leakage. At |z| >= z_sat the neuron is saturated (p = 1, fires
every step); within +/- z_sat firing scales linearly with magnitude. (Only
~0.1% of real points reach saturation, so the mapping is effectively linear over
the observed range.)

--------------------------------------------------------------------------------
Polarity (kept identical to the delta encoder for a fair comparison)
--------------------------------------------------------------------------------
Two channels, **ON / OFF** (``polarity="onoff"``, default): the ON channel
carries the intensity of positive excursions, the OFF channel of negative ones:

    p_on  = clip(max(+z, 0) / z_sat, 0, 1)
    p_off = clip(max(-z, 0) / z_sat, 0, 1)

For any given ``z`` only one of the two is non-zero (a value is either above or
below the mean), so ON and OFF never co-fire -- the same 2-channel, mutually
exclusive layout as the delta encoder, differing only in *what* is encoded
(instantaneous level vs. change). ``polarity="mag"`` gives a single |z| channel.

--------------------------------------------------------------------------------
Stochasticity
--------------------------------------------------------------------------------
Rate coding is inherently stochastic: spikes are Bernoulli(p) draws, so the same
input yields different spike trains on different draws (unlike the deterministic
delta encoder -- another honest point of contrast). Draws come from a seeded
NumPy ``Generator`` (``seed`` default 42) so a run is reproducible.

--------------------------------------------------------------------------------
Shapes (identical to delta_encode)
--------------------------------------------------------------------------------
Input  ``x`` : (..., T)          -- leading batch dims, T = time axis last.
Output       : (..., T, C)       -- C = 2 ("onoff", ch0=ON/ch1=OFF) or 1 ("mag").
                                    int8, values {0,1}.

    python -m src.encoding.rate      # density comparison + verification on real windows
"""

from __future__ import annotations

import numpy as np

from src.encoding.delta import spike_rate

# Saturation point in z-score units: |z| >= RATE_Z_SAT fires every step (p=1).
# Fixed constant (not data-fit) -> leakage-free. 3.0 std saturates only ~0.1% of
# real points, so firing probability is ~linear in magnitude over the range.
RATE_Z_SAT = 3.0

# Default RNG seed for the Bernoulli draws (rate coding is stochastic).
RATE_SEED = 42


def rate_intensity(x: np.ndarray, z_sat: float = RATE_Z_SAT,
                   polarity: str = "onoff") -> np.ndarray:
    """Deterministic firing-probability map (no sampling).

    Returns the per-slot spike probabilities the encoder would draw from, of
    shape (..., T, C). Exposed separately so the rate property can be checked
    against empirical spike frequencies without re-deriving the mapping.
    """
    if z_sat <= 0:
        raise ValueError(f"z_sat must be > 0, got {z_sat}")
    if polarity not in ("onoff", "mag"):
        raise ValueError(f"polarity must be 'onoff' or 'mag', got {polarity!r}")

    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 0:
        raise ValueError("x must have at least a time axis")

    if polarity == "onoff":
        p_on = np.clip(np.maximum(x, 0.0) / z_sat, 0.0, 1.0)
        p_off = np.clip(np.maximum(-x, 0.0) / z_sat, 0.0, 1.0)
        return np.stack([p_on, p_off], axis=-1)          # (..., T, 2)
    p_mag = np.clip(np.abs(x) / z_sat, 0.0, 1.0)
    return p_mag[..., None]                               # (..., T, 1)


def rate_encode(
    x: np.ndarray,
    z_sat: float = RATE_Z_SAT,
    polarity: str = "onoff",
    rng: np.random.Generator | None = None,
    seed: int = RATE_SEED,
) -> np.ndarray:
    """Encode a (batched) time series into rate (Poisson/Bernoulli) spikes.

    At each timestep/channel, draw a spike with probability proportional to the
    signal's instantaneous magnitude (see module docstring). Dense by design --
    the foil for the delta encoder.

    Args:
        x: array of shape (..., T); time is the last axis. Assumed z-scored.
        z_sat: saturation magnitude in z-score units (> 0).
        polarity: "onoff" -> 2 channels [ON, OFF]; "mag" -> 1 channel |z|.
        rng: optional NumPy Generator; if None a seeded one is created.
        seed: seed used when ``rng`` is None (reproducible draws).

    Returns:
        int8 array of shape (..., T, C); C = 2 ("onoff") or 1 ("mag").
    """
    p = rate_intensity(x, z_sat, polarity)
    if rng is None:
        rng = np.random.default_rng(seed)
    spikes = (rng.random(p.shape) < p).astype(np.int8)
    return spikes


def main() -> None:
    from src.data.dataset import build_windowed_dataset
    from src.encoding.delta import DELTA_THRESHOLD, delta_encode

    train_ws, _, _, meta = build_windowed_dataset()
    X, y = train_ws.X, train_ws.y
    pos, neg = X[y == 1], X[y == 0]

    # --- Density comparison: rate (dense, level) vs delta (sparse, change) ---
    r_neg = spike_rate(rate_encode(neg, polarity="onoff"))
    r_pos = spike_rate(rate_encode(pos, polarity="onoff"))
    d_neg = spike_rate(delta_encode(neg, DELTA_THRESHOLD, "onoff"))
    d_pos = spike_rate(delta_encode(pos, DELTA_THRESHOLD, "onoff"))
    print("=== 3.2 Rate encoder -- ON/OFF density on TRAIN windows ===")
    print(f"train windows: {len(X)} (pos={len(pos)}, neg={len(neg)}),"
          f" win_len={meta['win_len']}")
    print()
    print("  encoder            | normal | anomaly")
    print("  -------------------+-----------------")
    print(f"  rate  (z_sat={RATE_Z_SAT}) | {r_neg:6.3f} | {r_pos:6.3f}")
    print(f"  delta (theta={DELTA_THRESHOLD}) | {d_neg:6.3f} | {d_pos:6.3f}")
    print(f"  -> rate fires {r_neg / d_neg:.1f}x more on NORMAL windows"
          f" (dense-by-design foil).")

    # --- Verify on real windows at the defaults ------------------------------
    onoff = rate_encode(X, polarity="onoff")
    mag = rate_encode(X, polarity="mag")

    print()
    print(f"=== Verification @ z_sat={RATE_Z_SAT} (polarity=onoff, seed={RATE_SEED}) ===")
    print(f"input  X shape   : {X.shape}  (n_windows, T)")
    print(f"onoff  shape     : {onoff.shape}  (n, T, 2=[ON,OFF])")
    print(f"mag    shape     : {mag.shape}  (n, T, 1)")
    print(f"dtype / values   : {onoff.dtype}, unique={np.unique(onoff).tolist()}")

    # Structural checks (assert loudly).
    assert onoff.shape == (X.shape[0], X.shape[1], 2)
    assert mag.shape == (X.shape[0], X.shape[1], 1)
    assert set(np.unique(onoff).tolist()) <= {0, 1}
    # ON/OFF mutually exclusive: a value is either above or below the mean, so
    # the opposite channel has p=0 and cannot fire.
    assert not np.any((onoff[..., 0] == 1) & (onoff[..., 1] == 1)), \
        "ON and OFF fired at the same step"
    # Reproducibility: same seed -> identical spikes; different seed -> differs.
    again = rate_encode(X, polarity="onoff", seed=RATE_SEED)
    assert np.array_equal(onoff, again), "same seed produced different spikes"
    other = rate_encode(X, polarity="onoff", seed=RATE_SEED + 1)
    assert not np.array_equal(onoff, other), "different seed produced identical spikes"
    print("structural checks: PASS (binary, ON/OFF exclusive, seed-reproducible,"
          " seed-sensitive)")

    # --- Rate property: empirical spike frequency ~ intensity probability ----
    # Average many Bernoulli draws of the real windows; the mean spike rate per
    # slot must converge to the deterministic intensity p. This is what makes it
    # a *rate* code.
    p = rate_intensity(X, RATE_Z_SAT, "onoff")
    trials = 400
    rng = np.random.default_rng(0)
    acc = np.zeros_like(p)
    for _ in range(trials):
        acc += (rng.random(p.shape) < p)
    emp = acc / trials
    max_err = float(np.abs(emp - p).max())
    print(f"rate property    : empirical freq vs intensity over {trials} draws,"
          f" max|emp-p|={max_err:.3f}  (-> 0 as trials grow)")
    assert max_err < 0.1, "empirical spike frequency does not track intensity"

    # A concrete anomaly window vs a concrete normal window.
    pos_i = int(np.argmax(y == 1))
    neg_i = int(np.argmax(y == 0))
    for tag, i in (("anomaly window (y=1)", pos_i), ("normal window (y=0)", neg_i)):
        print()
        print(f"--- one {tag} ---")
        print(f"start idx        : {int(train_ws.starts[i])}")
        print("signal (z)       : " + " ".join(f"{v:+.1f}" for v in X[i]))
        print("ON  channel      : " + " ".join(str(int(v)) for v in onoff[i, :, 0]))
        print("OFF channel      : " + " ".join(str(int(v)) for v in onoff[i, :, 1]))
        print(f"spike density    : {spike_rate(onoff[i]):.3f}")


if __name__ == "__main__":
    main()
