"""Full spiking neural network: encoder -> LIF -> LIF -> readout.

Assembles the from-scratch pieces (delta encoder from Phase 3, the LIF neuron and
surrogate from 4.1/4.2) into the classifier SpikeScope actually trains. It maps a
normalized telemetry window to a single anomaly logit by running a genuine
**forward pass over time**: at every timestep spikes propagate one layer forward,
membrane potentials integrate, and the output evidence accumulates.

--------------------------------------------------------------------------------
Architecture
--------------------------------------------------------------------------------
    window x            (B, T)                normalized CPU signal, T=24
      |  delta encode (ON/OFF, non-differentiable, fixed)   [Phase 3, primary]
      v
    spikes              (B, T, 2)             event stream, values {0,1}
      |  fc1 : Linear(2 -> H1)   per timestep      (learnable)
      v  LIF layer 1                                (spiking, leaky)
    s1                  (B, T, H1)            hidden spike train
      |  fc2 : Linear(H1 -> H2)  per timestep      (learnable)
      v  LIF layer 2                                (spiking, leaky)
    s2                  (B, T, H2)            hidden spike train
      |  fc_out : Linear(H2 -> 1) per timestep,  accumulated over time
      v  non-spiking leaky-integrator readout       (learnable)
    logit               (B,)                  anomaly score for the window

**Encoder placement.** The delta encoder is a fixed, deterministic,
non-differentiable transform (Phase 3.4), so it lives at the front of the network
but carries no gradient -- learning starts at ``fc1``. Putting it inside
``forward`` makes the model a single "normalized window in, logit out" object for
training and the live demo, exactly matching the encoder->...->readout spec.

**Why two LIF layers.** One hidden layer would be a thin linear-in-spikes model;
two gives the network the depth to combine the ON/OFF event stream into temporal
features (edge bursts -> "anomaly-ness") while staying tiny (energy project, ~4k
points of data). Sizes are small on purpose: H1=32, H2=16.

**Readout.** The output unit does not spike. It is a leaky integrator: each step
it adds ``fc_out(s2_t)`` to a decaying membrane; the logit is that accumulated
membrane, time-averaged. Rate-style decoding (integrate the second layer's
activity into one score) that stays fully differentiable through the surrogate
spikes below it. Only the two hidden layers emit countable spikes -- that is the
activity the Phase 7 energy analysis meters (spike-counting hooks added in 4.4).

    python -m src.models.snn        # forward pass on real batches, shape checks
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from src.encoding import PRIMARY_POLARITY, primary_encode
from src.models.lif import LIF, LIF_DECAY, LIF_THRESHOLD

# Small hidden sizes (small dataset + energy focus). Revisit in Phase 5.
HIDDEN1 = 32
HIDDEN2 = 16
# Leak on the non-spiking readout integrator (own constant; no threshold/reset).
READOUT_DECAY = 0.9


class SpikeSNN(nn.Module):
    """Encoder -> LIF -> LIF -> leaky-readout anomaly classifier.

    The encoder is fixed/non-differentiable; ``fc1``, ``fc2`` and ``fc_out`` are
    the learnable weights. ``forward`` returns a per-window logit (pass it through
    BCEWithLogits in Phase 5).
    """

    def __init__(
        self,
        hidden1: int = HIDDEN1,
        hidden2: int = HIDDEN2,
        decay: float = LIF_DECAY,
        threshold: float = LIF_THRESHOLD,
        readout_decay: float = READOUT_DECAY,
    ) -> None:
        super().__init__()
        # Input channels come from the locked primary encoder (ON/OFF -> 2).
        self.in_channels = 2 if PRIMARY_POLARITY == "onoff" else 1

        # Per-timestep linear projections (applied identically at every step).
        self.fc1 = nn.Linear(self.in_channels, hidden1)
        self.fc2 = nn.Linear(hidden1, hidden2)
        self.fc_out = nn.Linear(hidden2, 1)

        # Two spiking hidden layers.
        self.lif1 = LIF(decay=decay, threshold=threshold)
        self.lif2 = LIF(decay=decay, threshold=threshold)

        self.register_buffer("readout_decay", torch.tensor(float(readout_decay)))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Delta-encode normalized windows (B, T) -> spike tensor (B, T, C_in).

        Non-differentiable by design (fixed delta modulation via numpy); returns
        a detached float tensor on ``x``'s device. Learning begins at ``fc1``.
        """
        if x.dim() != 2:
            raise ValueError(f"expected windows (B, T), got shape {tuple(x.shape)}")
        spikes_np = primary_encode(x.detach().cpu().numpy())      # (B, T, C) int8
        return torch.from_numpy(spikes_np).to(dtype=x.dtype, device=x.device)

    def forward(self, x: torch.Tensor, return_spikes: bool = False):
        """Run the network over time for a batch of windows.

        Args:
            x: normalized windows (B, T).
            return_spikes: if True, also return the hidden spike trains
                {"s1": (B,T,H1), "s2": (B,T,H2)} for spike-counting / rasters.

        Returns:
            logits (B,), or (logits, spikes_dict) if ``return_spikes``.
        """
        spikes = self.encode(x)                       # (B, T, C_in)
        B, T, _ = spikes.shape
        dev, dt = spikes.device, spikes.dtype

        # Per-layer membrane state, carried across the time loop.
        v1 = torch.zeros(B, self.fc1.out_features, device=dev, dtype=dt)
        v2 = torch.zeros(B, self.fc2.out_features, device=dev, dtype=dt)
        out_mem = torch.zeros(B, 1, device=dev, dtype=dt)   # readout integrator

        s1_rec = [] if return_spikes else None
        s2_rec = [] if return_spikes else None

        for t in range(T):
            i1 = self.fc1(spikes[:, t])               # (B, H1) input current
            s1, _, v1 = self.lif1.step(i1, v1)        # spike + carry membrane
            i2 = self.fc2(s1)                         # (B, H2)
            s2, _, v2 = self.lif2.step(i2, v2)
            # Non-spiking leaky readout: integrate layer-2 activity over time.
            out_mem = self.readout_decay * out_mem + self.fc_out(s2)
            if return_spikes:
                s1_rec.append(s1)
                s2_rec.append(s2)

        logits = (out_mem / T).squeeze(-1)            # (B,) time-averaged evidence
        if return_spikes:
            spikes_dict = {
                "s1": torch.stack(s1_rec, dim=1),     # (B, T, H1)
                "s2": torch.stack(s2_rec, dim=1),     # (B, T, H2)
            }
            return logits, spikes_dict
        return logits

    def count_spikes(self, x: torch.Tensor) -> dict:
        """Per-layer spike counts + sparsity for one batch of windows (B, T).

        Runs a forward pass and meters the activity of every spiking stage:
        the fixed input encoder and the two LIF hidden layers (the readout does
        not spike). This is the raw activity the Phase 7 energy estimate uses --
        SNN compute is proportional to how many spikes actually fire.

        Returns a dict ``{layer_name: stats}`` where ``stats`` holds (see
        :func:`layer_spike_stats`) total spikes, spike density, spikes-per-window
        and active-neuron %. Computed under ``no_grad`` (metering, not training).
        """
        with torch.no_grad():
            enc = self.encode(x)                         # (B, T, C_in)
            _, spk = self.forward(x, return_spikes=True)
        trains = {"input": enc, "layer1": spk["s1"], "layer2": spk["s2"]}
        return {name: layer_spike_stats(s) for name, s in trains.items()}

    def extra_repr(self) -> str:
        return (f"in_channels={self.in_channels}, hidden1={self.fc1.out_features}, "
                f"hidden2={self.fc2.out_features}, readout_decay="
                f"{self.readout_decay.item():.2f}")


# ----------------------------------------------------------------------------
# Spike-counting instrumentation (Phase 4.4) -- feeds the Phase 7 energy story.
# ----------------------------------------------------------------------------
def layer_spike_stats(s: torch.Tensor) -> dict:
    """Metrics for one layer's spike train ``s`` of shape (B, T, N).

    * total_spikes          -- number of 1s emitted across the whole batch.
    * n_neurons / n_steps    -- N and T (layer width, window length).
    * n_slots               -- B*T*N possible spike slots (the denominator).
    * density               -- total_spikes / n_slots, the fraction of slots that
                               fire (0 = silent, 1 = every slot). Same "spike
                               density" definition used for the encoders in Ph3.
    * spikes_per_window     -- total_spikes / B, avg spikes this layer emits for
                               one input window (the per-inference activity).
    * active_neuron_pct     -- averaged over windows, the % of the layer's neurons
                               that fire at least once during that window. The
                               "how many neurons wake up per input" number -- the
                               event-driven sparsity claim, per-window.
    * ever_active_pct       -- % of neurons that fire at least once anywhere in
                               the batch (dead-unit check).
    """
    if s.dim() != 3:
        raise ValueError(f"expected spike train (B, T, N), got {tuple(s.shape)}")
    B, T, N = s.shape
    s = s.detach()
    total = int(s.sum().item())
    fired_in_window = (s.sum(dim=1) > 0)                 # (B, N) neuron active in its window
    active_pct = 100.0 * fired_in_window.float().mean(dim=1).mean().item()
    ever_active_pct = 100.0 * (s.sum(dim=(0, 1)) > 0).float().mean().item()
    n_slots = B * T * N
    return {
        "total_spikes": total,
        "n_neurons": N,
        "n_steps": T,
        "n_windows": B,
        "n_slots": n_slots,
        "density": total / n_slots,
        "spikes_per_window": total / B,
        "active_neuron_pct": active_pct,
        "ever_active_pct": ever_active_pct,
    }


def spike_activity_report(model: "SpikeSNN", loader) -> dict:
    """Aggregate per-layer spike activity over a whole DataLoader.

    Accumulates raw counts across all batches (so the numbers are dataset-level
    and reproducible, not batch-dependent) and returns the same per-layer stats
    as :func:`layer_spike_stats`, plus dataset totals. This is the reproducible
    activity summary Phase 7 will convert into an energy/compute proxy and write
    to ``metrics.json``.
    """
    model.eval()
    layers = ("input", "layer1", "layer2")
    acc = {L: {"spikes": 0, "slots": 0, "windows": 0, "active_win_sum": 0.0,
               "ever": None, "N": None, "T": None} for L in layers}
    with torch.no_grad():
        for x, _ in loader:
            enc = model.encode(x)
            _, spk = model(x, return_spikes=True)
            trains = {"input": enc, "layer1": spk["s1"], "layer2": spk["s2"]}
            for L, s in trains.items():
                B, T, N = s.shape
                a = acc[L]
                a["spikes"] += int(s.sum().item())
                a["slots"] += B * T * N
                a["windows"] += B
                a["N"], a["T"] = N, T
                a["active_win_sum"] += (s.sum(dim=1) > 0).float().mean(dim=1).sum().item()
                ever = (s.sum(dim=(0, 1)) > 0)
                a["ever"] = ever if a["ever"] is None else (a["ever"] | ever)

    report = {}
    for L, a in acc.items():
        report[L] = {
            "total_spikes": a["spikes"],
            "n_neurons": a["N"],
            "n_steps": a["T"],
            "n_windows": a["windows"],
            "n_slots": a["slots"],
            "density": a["spikes"] / a["slots"],
            "spikes_per_window": a["spikes"] / a["windows"],
            "active_neuron_pct": 100.0 * a["active_win_sum"] / a["windows"],
            "ever_active_pct": 100.0 * a["ever"].float().mean().item(),
        }
    return report


# ----------------------------------------------------------------------------
# Forward-pass + shape verification (run: python -m src.models.snn)
# ----------------------------------------------------------------------------
def main() -> None:
    torch.manual_seed(42)
    np.random.seed(42)

    from src.data.dataset import build_windowed_dataset, make_dataloaders

    train_ws, test_ws, _scaler, meta = build_windowed_dataset()
    train_loader, test_loader = make_dataloaders(train_ws, test_ws)
    T = meta["win_len"]

    model = SpikeSNN()
    n_params = sum(p.numel() for p in model.parameters())
    print("=== 4.3 Full SNN: encoder -> LIF -> LIF -> readout ===")
    print(f"model: {model.extra_repr()}")
    print(f"learnable params : {n_params}  (fc1 + fc2 + fc_out; encoder/LIF have none)")
    print(f"window length T  : {T}")
    print()

    # --- One real training batch through the network -----------------------
    xb, yb = next(iter(train_loader))
    print(f"input batch x    : {tuple(xb.shape)}  (B, T), dtype {xb.dtype}")
    logits, spk = model(xb, return_spikes=True)

    print("--- forward pass output shapes ---")
    print(f"encoded spikes   : {tuple(model.encode(xb).shape)}  (B, T, C_in)")
    print(f"layer-1 spikes s1: {tuple(spk['s1'].shape)}  (B, T, H1)")
    print(f"layer-2 spikes s2: {tuple(spk['s2'].shape)}  (B, T, H2)")
    print(f"logits           : {tuple(logits.shape)}  (B,), dtype {logits.dtype}")

    B = xb.shape[0]
    assert logits.shape == (B,), "readout must yield one logit per window"
    assert spk["s1"].shape == (B, T, HIDDEN1)
    assert spk["s2"].shape == (B, T, HIDDEN2)
    assert model.encode(xb).shape == (B, T, model.in_channels)
    # Hidden layers emit genuine binary spikes.
    assert set(spk["s1"].detach().unique().tolist()) <= {0.0, 1.0}, "s1 not binary"
    assert set(spk["s2"].detach().unique().tolist()) <= {0.0, 1.0}, "s2 not binary"
    # Logits are finite real numbers (ready for BCEWithLogits).
    assert torch.all(torch.isfinite(logits)), "non-finite logits"
    print("PASS: shapes correct, hidden spikes binary, logits finite.")
    print()

    # --- The network is alive (untrained, but spikes propagate) ------------
    d1 = spk["s1"].mean().item()
    d2 = spk["s2"].mean().item()
    print("--- activity (untrained; tuning is Phase 5) ---")
    print(f"layer-1 spike density : {d1:.3f}")
    print(f"layer-2 spike density : {d2:.3f}")
    print(f"logit range           : [{logits.min():.4f}, {logits.max():.4f}]")
    print()

    # --- Gradient flows end-to-end through the surrogate -------------------
    loss = nn.functional.binary_cross_entropy_with_logits(logits, yb)
    loss.backward()
    grads = {n: (p.grad is not None and torch.any(p.grad != 0).item())
             for n, p in model.named_parameters()}
    print("--- gradient reaches every learnable layer ---")
    for n, ok in grads.items():
        print(f"  {n:16s} grad flowing: {ok}")
    assert all(grads.values()), "some learnable weights received no gradient"
    print(f"loss (untrained) : {loss.item():.4f}")
    print()

    # --- Whole loaders run without error (all batch sizes) -----------------
    n_train = sum(model(x).shape[0] for x, _ in train_loader)
    n_test = sum(model(x).shape[0] for x, _ in test_loader)
    print(f"forward over all batches: train {n_train} windows, test {n_test} windows")
    assert n_train == meta["n_train_windows"] and n_test == meta["n_test_windows"]
    print("PASS: full train/test loaders forward cleanly.")
    print()

    # --- 4.4 per-layer spike counting -------------------------------------
    print("=== 4.4 Per-layer spike counting (feeds Phase 7 energy) ===")
    # Single-batch metering.
    stats = model.count_spikes(xb)
    print("--- one batch (B=32) ---")
    print("  layer  | neurons | total spikes | density | spikes/window | active-neuron %")
    print("  -------+---------+--------------+---------+---------------+----------------")
    for L in ("input", "layer1", "layer2"):
        st = stats[L]
        print(f"  {L:6s} |   {st['n_neurons']:4d}  |    {st['total_spikes']:7d}   |"
              f"  {st['density']:.3f}  |    {st['spikes_per_window']:8.2f}   |"
              f"     {st['active_neuron_pct']:6.2f}")

    # Dataset-level report over the whole train loader (reproducible totals).
    report = spike_activity_report(model, train_loader)
    print()
    print(f"--- whole train stream ({n_train} windows) ---")
    print("  layer  | total spikes | density | spikes/window | active-neuron % | ever-active %")
    print("  -------+--------------+---------+---------------+-----------------+--------------")
    for L in ("input", "layer1", "layer2"):
        st = report[L]
        print(f"  {L:6s} |    {st['total_spikes']:7d}   |  {st['density']:.3f}  |"
              f"    {st['spikes_per_window']:8.2f}   |     {st['active_neuron_pct']:6.2f}"
              f"      |    {st['ever_active_pct']:6.2f}")
    print()

    # Independent recount: sum s1/s2 spikes directly from a fresh pass over the
    # loader and confirm the report's accumulator matches exactly.
    man1 = man2 = man_in = man_w = 0
    with torch.no_grad():
        for x, _ in train_loader:
            man_in += int(model.encode(x).sum().item())
            _, spk_i = model(x, return_spikes=True)
            man1 += int(spk_i["s1"].sum().item())
            man2 += int(spk_i["s2"].sum().item())
            man_w += x.shape[0]
    print("--- verification ---")
    print(f"independent recount: input={man_in} layer1={man1} layer2={man2} "
          f"windows={man_w}")
    assert report["input"]["total_spikes"] == man_in, "input count mismatch"
    assert report["layer1"]["total_spikes"] == man1, "layer1 count mismatch"
    assert report["layer2"]["total_spikes"] == man2, "layer2 count mismatch"
    assert report["layer1"]["n_windows"] == man_w == n_train, "window count mismatch"
    # Sanity bounds on every derived metric.
    for L in ("input", "layer1", "layer2"):
        st = report[L]
        assert 0.0 <= st["density"] <= 1.0, f"{L} density out of [0,1]"
        assert 0.0 <= st["active_neuron_pct"] <= 100.0, f"{L} active% out of range"
        assert st["ever_active_pct"] >= st["active_neuron_pct"] - 1e-6, \
            f"{L} ever-active must be >= per-window active"
        # density == spikes / (windows * steps * neurons), cross-check.
        expect_d = st["total_spikes"] / (st["n_windows"] * st["n_steps"] * st["n_neurons"])
        assert abs(st["density"] - expect_d) < 1e-9, f"{L} density formula mismatch"
    print("PASS: report matches independent recount; all derived metrics in range.")
    print()
    print("ALL SNN FORWARD-PASS + SPIKE-COUNT TESTS PASSED.")


if __name__ == "__main__":
    main()
