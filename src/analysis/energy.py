"""Energy & compute analysis for the trained SNN (Phase 7).

--------------------------------------------------------------------------------
7.1 -- Spike counting, per-layer sparsity, active-neuron % (this file, for now)
--------------------------------------------------------------------------------
The whole point of SpikeScope is that an event-driven SNN stays computationally
silent during normal operation and only "fires" on anomalies. This module turns
that claim into real, reproducible numbers by metering the **trained** network on
the untouched W2 test stream.

It reuses the exact spike-counting instrumentation written in Phase 4.4
(:func:`src.models.snn.spike_activity_report`), but runs it on the trained
checkpoint (``models/snn.pth``) rather than the untrained model that 4.4's demo
metered. Training changes the weights, so it changes how often each layer fires --
these are the honest post-training activity numbers the energy story rests on.

For each spiking stage (the fixed input encoder + the two LIF hidden layers) we
report, over the whole test stream:

  * total spikes        -- how many 1s the layer emitted across all test windows.
  * density             -- fraction of spike slots (windows x steps x neurons)
                           that fired. Low density = sparse = cheap.
  * sparsity = 1 - density -- the fraction of slots that stayed SILENT. This is
                           the headline "the network is quiet" number.
  * active-neuron %     -- averaged over windows, the % of a layer's neurons that
                           fire at least once per input window (how many neurons
                           "wake up" for a typical input).
  * spikes / window     -- average spikes the layer emits per inference.

The readout unit does not spike (leaky integrator), so it is not metered here.

Scope note (one task at a time): 7.1 is SNN spike counting only. Estimating ops
(spikes -> additions vs LSTM dense MACs) is 7.2, the headline compute/energy
proxy is 7.3, and consolidating everything into ``models/metrics.json`` is 7.4.
This file writes a 7.1-specific artifact (``models/snn_energy.json``) so the raw
activity is traceable now without pre-empting 7.4.

    python -m src.analysis.energy      # meter the trained SNN on the W2 test stream
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from src.data.dataset import build_windowed_dataset, make_dataloaders
from src.models.snn import spike_activity_report
from src.train.train_lstm import load_lstm
from src.train.train_snn import load_snn

REPO_ROOT = Path(__file__).resolve().parents[2]
ENERGY_PATH = REPO_ROOT / "models" / "snn_energy.json"
COMPUTE_PATH = REPO_ROOT / "models" / "compute_estimate.json"
ENERGY_PROXY_PATH = REPO_ROOT / "models" / "energy_proxy.json"

# --------------------------------------------------------------------------
# 7.3 -- Per-op energy costs (LITERATURE-TYPICAL, NOT measured here)
# --------------------------------------------------------------------------
# Source: Horowitz, M. (2014), "1.1 Computing's energy problem (and what we can
# do about it)," IEEE ISSCC 2014, pp. 10-14 -- the canonical per-operation energy
# table, at a 45 nm process, 32-bit operands. From that table:
#     32-bit FLOAT add   ~ 0.9 pJ
#     32-bit FLOAT mult  ~ 3.7 pJ   -> a 32-bit FLOAT MAC (mult+add) ~ 4.6 pJ
# The SNN-energy literature adopts exactly these to price the two op types:
#   * an SNN synaptic op is an ACCUMULATE (a single add)          -> E_AC  ~ 0.9 pJ
#   * an ANN/LSTM synaptic op is a MULTIPLY-ACCUMULATE            -> E_MAC ~ 4.6 pJ
# e.g. Sengupta et al. (2019), "Going Deeper in Spiking Neural Networks," Front.
# Neurosci.; Rathi & Roy, "DIET-SNN" (2021) -- both weight AC vs MAC by these
# Horowitz 45 nm figures. So E_MAC/E_AC ~ 5.1x per operation.
#
# THESE ARE ESTIMATES, NOT A HARDWARE MEASUREMENT. Caveats carried into the
# output: (1) 45 nm / 32-bit float -- other nodes and lower precision shift both
# numbers (and their ratio); (2) this prices ARITHMETIC only. Horowitz's own point
# was that MEMORY MOVEMENT, not arithmetic, dominates real energy (a 32-bit DRAM
# read is ~640 pJ, hundreds of times a MAC); this proxy ignores memory, dataflow
# and control, so it reflects arithmetic intensity, not full-system energy.
E_AC_PJ = 0.9      # 32-bit FP add  (Horowitz 2014, 45 nm)  -- one SNN accumulate
E_MAC_PJ = 4.6     # 32-bit FP MAC  (Horowitz 2014, 45 nm)  -- one LSTM MAC

# The spiking stages the SNN meters (the readout does not spike).
SPIKING_LAYERS = ("input", "layer1", "layer2")


def snn_test_energy(ckpt_path: Path | None = None) -> dict:
    """Meter the trained SNN's spike activity over the whole W2 test stream.

    Loads ``models/snn.pth``, builds the held-out test loader (stream order,
    shuffle=False) and runs the Phase-4.4 :func:`spike_activity_report`, then
    adds a network-wide aggregate (total spikes summed over the spiking layers
    and the overall spike density / sparsity across all their slots).

    Returns a JSON-ready dict: per-layer stats + an ``overall`` summary + the
    checkpoint / test-set metadata needed to interpret the numbers.
    """
    kwargs = {} if ckpt_path is None else {"ckpt_path": ckpt_path}
    model, ckpt = load_snn(**kwargs)

    # Rebuild the exact W2 test windows the evaluation used. The second loader
    # from make_dataloaders is the test loader (shuffle=False -> stream order).
    train_ws, test_ws, _scaler, meta = build_windowed_dataset()
    seed = ckpt.get("seed", 42)
    _train_loader, test_loader = make_dataloaders(train_ws, test_ws, seed=seed)

    report = spike_activity_report(model, test_loader)

    # Network-wide aggregate over the spiking layers (input + 2 hidden).
    total_spikes = sum(report[L]["total_spikes"] for L in SPIKING_LAYERS)
    total_slots = sum(report[L]["n_slots"] for L in SPIKING_LAYERS)
    n_windows = report["layer1"]["n_windows"]      # same for every layer
    overall_density = total_spikes / total_slots

    layers = {}
    for L in SPIKING_LAYERS:
        st = report[L]
        layers[L] = {
            "total_spikes": st["total_spikes"],
            "n_neurons": st["n_neurons"],
            "n_steps": st["n_steps"],
            "n_windows": st["n_windows"],
            "n_slots": st["n_slots"],
            "density": st["density"],
            "sparsity": 1.0 - st["density"],
            "spikes_per_window": st["spikes_per_window"],
            "active_neuron_pct": st["active_neuron_pct"],
            "ever_active_pct": st["ever_active_pct"],
        }

    return {
        "phase": "7.1",
        "model": "snn",
        "checkpoint": {
            "epoch": ckpt["epoch"],
            "val_loss": ckpt["val_loss"],
            "path": str(ckpt_path or (REPO_ROOT / "models" / "snn.pth")),
        },
        "test_region": "W2 (held-out; never seen in training or model selection)",
        "n_test_windows": n_windows,
        "n_test_positive_windows": int(test_ws.y.sum()),
        "window_len": int(meta["win_len"]),
        "layers": layers,
        "overall": {
            "total_spikes": total_spikes,
            "n_slots": total_slots,
            "density": overall_density,
            "sparsity": 1.0 - overall_density,
            "spikes_per_window": total_spikes / n_windows,
            "note": ("aggregate over the spiking stages (input encoder + 2 LIF "
                     "layers); the leaky-integrator readout does not spike"),
        },
    }


def save_energy(energy: dict, path: Path = ENERGY_PATH) -> None:
    """Write the 7.1 spike-activity artifact to JSON."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(energy, f, indent=2)


def print_energy(energy: dict) -> None:
    """Render the per-layer and overall spike activity as an aligned table."""
    ck = energy["checkpoint"]
    print("=== 7.1 SNN spike activity on the held-out W2 test stream ===")
    print(f"checkpoint   : epoch {ck['epoch']} (val_loss {ck['val_loss']:.5f})  "
          f"[trained]")
    print(f"test stream  : {energy['n_test_windows']} windows "
          f"({energy['n_test_positive_windows']} positive), "
          f"window length {energy['window_len']} steps")
    print()

    hdr = (f"{'layer':<8} {'neurons':>7} {'total spikes':>12} {'density':>8} "
           f"{'sparsity':>9} {'spikes/win':>11} {'active-neuron %':>16} "
           f"{'ever-active %':>14}")
    print(hdr)
    print("-" * len(hdr))
    for L in SPIKING_LAYERS:
        s = energy["layers"][L]
        print(f"{L:<8} {s['n_neurons']:>7} {s['total_spikes']:>12} "
              f"{s['density']:>8.4f} {s['sparsity']:>9.4f} "
              f"{s['spikes_per_window']:>11.2f} {s['active_neuron_pct']:>16.2f} "
              f"{s['ever_active_pct']:>14.2f}")
    o = energy["overall"]
    print("-" * len(hdr))
    print(f"{'OVERALL':<8} {'':>7} {o['total_spikes']:>12} "
          f"{o['density']:>8.4f} {o['sparsity']:>9.4f} "
          f"{o['spikes_per_window']:>11.2f}")
    print()
    print(f"Headline: across the spiking stages the trained SNN fires "
          f"{o['density']*100:.2f}% of its spike slots on the test stream "
          f"-> {o['sparsity']*100:.2f}% silent.")


def _verify(energy: dict) -> None:
    """Independent recount: re-run the loader and sum spikes directly.

    Confirms the reported per-layer totals match a from-scratch count (so the
    energy numbers are provably the real spike counts, not a bookkeeping error),
    and that every derived metric is internally consistent.
    """
    model, ckpt = load_snn()
    train_ws, test_ws, _scaler, _meta = build_windowed_dataset()
    seed = ckpt.get("seed", 42)
    _train_loader, test_loader = make_dataloaders(train_ws, test_ws, seed=seed)

    man = {L: 0 for L in SPIKING_LAYERS}
    n_windows = 0
    with torch.no_grad():
        for x, _ in test_loader:
            man["input"] += int(model.encode(x).sum().item())
            _, spk = model(x, return_spikes=True)
            man["layer1"] += int(spk["s1"].sum().item())
            man["layer2"] += int(spk["s2"].sum().item())
            n_windows += x.shape[0]

    print("--- verification (independent recount) ---")
    print(f"recount: input={man['input']} layer1={man['layer1']} "
          f"layer2={man['layer2']} windows={n_windows}")
    for L in SPIKING_LAYERS:
        assert energy["layers"][L]["total_spikes"] == man[L], f"{L} count mismatch"
        s = energy["layers"][L]
        assert abs(s["density"] + s["sparsity"] - 1.0) < 1e-12, f"{L} density+sparsity!=1"
        assert 0.0 <= s["density"] <= 1.0, f"{L} density out of [0,1]"
        assert 0.0 <= s["active_neuron_pct"] <= 100.0, f"{L} active% out of range"
        expect_d = s["total_spikes"] / (s["n_windows"] * s["n_steps"] * s["n_neurons"])
        assert abs(s["density"] - expect_d) < 1e-9, f"{L} density formula mismatch"
    assert energy["n_test_windows"] == n_windows, "window count mismatch"
    o = energy["overall"]
    assert o["total_spikes"] == sum(man.values()), "overall total mismatch"
    print("PASS: reported spike counts match the independent recount; all "
          "derived metrics consistent.")


# ============================================================================
# 7.2 -- Compute estimate: SNN event-driven ACs vs LSTM dense MACs
# ============================================================================
# --------------------------------------------------------------------------
# OP-COST MODEL (all assumptions stated here; nothing tuned to flatter the SNN)
# --------------------------------------------------------------------------
# We estimate the SYNAPTIC OPERATIONS each model performs to classify the whole
# W2 test stream (110 windows x T=24 steps). Synaptic ops are the standard,
# defensible compute proxy for SNN-vs-ANN comparisons (Merolla 2014; Davies/Loihi
# 2018; Rathi & Roy) because synapses vastly outnumber neurons, so they dominate
# the arithmetic in any non-trivial network.
#
# SNN synaptic op  =  ACCUMULATE (AC).
#   A spike is binary (0/1). When a presynaptic neuron spikes, it adds its weight
#   into EACH postsynaptic target -- one ADDITION per outgoing synapse (its
#   fan-out). No multiply, because you are adding weight*1, not weight*activation.
#   When it does NOT spike, that synapse does nothing. So the SNN's synaptic work
#   is EVENT-DRIVEN and scales with the actual spike count:
#       AC ops in a projection = (presynaptic spikes) x (fan-out)
#   This is why we weight each projection by that layer's REAL spike volume from
#   7.1 -- the op estimate must reflect where spikes actually happen, not a flat
#   sparsity %.
#
# LSTM synaptic op  =  MULTIPLY-ACCUMULATE (MAC).
#   Activations are real numbers, so every gate pre-activation is a dense
#   matrix-vector product: multiply each weight by its input and accumulate. A
#   single-layer LSTM(input=I, hidden=H) computes 4 gates, costing
#       4*H*I (input->gates, W_ih)  +  4*H*H (hidden->gates, W_hh)   MACs per step
#   and it pays this EVERY timestep regardless of how quiet the input is -- there
#   is no "silent" path. Over T steps plus the Linear(H->1) head (once per window):
#       MAC ops per window = (4H*I + 4H*H) * T  +  H
#
# WHY AC vs MAC IS A FAIR OP-COUNT COMPARISON.
#   We count ONE synaptic operation per synaptic event on BOTH sides (1 AC == 1
#   op, 1 MAC == 1 op), so the ratio is a like-for-like operation count. This is
#   deliberately CONSERVATIVE toward the SNN on energy: an AC (a single add, often
#   binary-gated) is physically cheaper than a MAC (a multiply plus an add on real
#   operands). Weighting ops by per-op energy (pJ) would only widen the SNN's
#   lead, so we leave that to 7.3 and do NOT apply it here -- 7.2 is a raw,
#   honest operation count.
#
# WHAT THIS COUNT EXCLUDES (symmetrically, both models) -- stated openly:
#   * SNN: the per-neuron-per-step soma overhead (membrane leak/threshold/reset)
#     and the Linear biases. These run every step regardless of spikes (a DENSE
#     cost) and are O(neurons), not O(synapses).
#   * LSTM: the gate nonlinearities (sigmoid/tanh), the Hadamard cell/hidden
#     updates, and the biases -- also O(hidden) dense elementwise work.
#   Excluding both is symmetric. But at THIS tiny scale these O(neurons) terms are
#   proportionally large (see :func:`_overhead_note`), so the clean synaptic-op
#   ratio is an idealization that holds better at larger scale; we report the
#   narrower "count-everything" figure honestly rather than hide it.


def snn_compute(energy: dict) -> dict:
    """Event-driven synaptic AC ops for the SNN, weighted by real spike volume.

    Each projection's op count = (spikes from its presynaptic layer, measured in
    7.1) x (fan-out = that projection's number of postsynaptic neurons). Fan-outs
    are read from the trained model so the numbers trace to the real architecture.
    Also computes a DENSE-SNN reference (every slot fires) to isolate how much of
    the saving is pure event-driven sparsity vs the architecture itself.
    """
    model, _ = load_snn()
    T = energy["window_len"]
    n_windows = energy["n_test_windows"]

    # Each projection: (presynaptic spike source, fan-out, presynaptic pop size).
    projections = {
        "fc1  (in->H1)": {
            "spikes": energy["layers"]["input"]["total_spikes"],
            "fan_out": model.fc1.out_features,          # 32
            "n_pre": model.in_channels,                 # 2 (dense-ref pop)
        },
        "fc2  (H1->H2)": {
            "spikes": energy["layers"]["layer1"]["total_spikes"],
            "fan_out": model.fc2.out_features,          # 16
            "n_pre": model.fc1.out_features,            # 32
        },
        "fc_out (H2->1)": {
            "spikes": energy["layers"]["layer2"]["total_spikes"],
            "fan_out": model.fc_out.out_features,       # 1
            "n_pre": model.fc2.out_features,            # 16
        },
    }

    per_proj, total_ac, dense_total = {}, 0, 0
    for name, p in projections.items():
        ac = p["spikes"] * p["fan_out"]                 # event-driven ACs
        dense = p["n_pre"] * T * n_windows * p["fan_out"]  # if every slot fired
        total_ac += ac
        dense_total += dense
        per_proj[name] = {
            "driven_by_spikes": p["spikes"],
            "fan_out": p["fan_out"],
            "ac_ops": ac,
            "dense_ref_ops": dense,
        }
    # Fill in each projection's share of the SNN op budget (where compute goes).
    for name in per_proj:
        per_proj[name]["pct_of_ops"] = 100.0 * per_proj[name]["ac_ops"] / total_ac

    return {
        "unit": "AC (accumulate = one addition per spike per fan-out synapse)",
        "event_driven": True,
        "projections": per_proj,
        "total_ac_ops": total_ac,
        "ops_per_window": total_ac / n_windows,
        "dense_ref_ops": dense_total,
        "sparsity_speedup_vs_dense_snn": dense_total / total_ac,
    }


def lstm_compute(n_windows: int, T: int) -> dict:
    """Dense synaptic MAC ops for the LSTM baseline (fixed cost every step).

    Read the trained LSTM's dimensions and count the gate matrix-multiply MACs
    per step (W_ih + W_hh), paid at EVERY timestep, plus the linear head once per
    window. Self-checks the per-step MAC count against the actual weight tensors.
    """
    model, _ = load_lstm()
    H, I = model.hidden_size, model.input_size
    assert model.num_layers == 1, "op model assumes a single LSTM layer"

    macs_ih = 4 * H * I                                  # input -> 4 gates
    macs_hh = 4 * H * H                                  # hidden -> 4 gates
    macs_per_step = macs_ih + macs_hh
    # Self-check: MAC-generating weights == W_ih + W_hh element counts.
    w_ih = model.lstm.weight_ih_l0.numel()
    w_hh = model.lstm.weight_hh_l0.numel()
    assert macs_per_step == w_ih + w_hh, "LSTM MAC/step != weight-tensor count"

    head_macs = model.fc.in_features                     # Linear(H->1), once/window
    per_window = macs_per_step * T + head_macs
    total = per_window * n_windows

    return {
        "unit": "MAC (multiply-accumulate on real operands)",
        "event_driven": False,
        "macs_per_step": macs_per_step,
        "gate_breakdown": {"W_ih": macs_ih, "W_hh": macs_hh},
        "steps_per_window": T,
        "head_macs_per_window": head_macs,
        "ops_per_window": per_window,
        "total_mac_ops": total,
        "note": "paid on every timestep regardless of input activity (no silent path)",
    }


def _overhead_note(energy: dict) -> dict:
    """Honest magnitude of the per-neuron overhead the synaptic-op count excludes.

    Order-of-magnitude only (implementation-dependent; no false precision). The
    point is to show these O(neurons) terms are NOT negligible at this tiny scale,
    so the clean synaptic-op ratio is an idealization.
    """
    T = energy["window_len"]
    n_windows = energy["n_test_windows"]
    model, _ = load_snn()
    # SNN dense per-step overhead, run regardless of spikes:
    #   membrane update per hidden neuron/step ~ leak(mul) + threshold(cmp)
    #     + reset(sub) ~ 3 ops; plus one Linear-bias add per neuron/step.
    hidden_neurons = model.fc1.out_features + model.fc2.out_features       # 48
    bias_neurons = hidden_neurons + model.fc_out.out_features              # 49
    membrane_ops = 3 * hidden_neurons * T * n_windows
    bias_ops = bias_neurons * T * n_windows
    snn_overhead = membrane_ops + bias_ops
    # LSTM elementwise (gates' sigmoid/tanh, Hadamard, biases) ~ order 15 ops per
    # hidden unit per step -- same order of magnitude, kept as a rough estimate.
    lstm_model, _ = load_lstm()
    lstm_overhead = 15 * lstm_model.hidden_size * T * n_windows
    return {
        "note": ("order-of-magnitude only; excluded from the synaptic-op counts "
                 "on both sides. Shown so the synaptic-op ratio is not oversold."),
        "snn_dense_overhead_ops_approx": snn_overhead,
        "lstm_elementwise_overhead_ops_approx": lstm_overhead,
    }


def compute_comparison() -> dict:
    """Assemble the 7.2 SNN-vs-LSTM compute estimate on the W2 test stream."""
    energy = snn_test_energy()
    T = energy["window_len"]
    n_windows = energy["n_test_windows"]

    snn = snn_compute(energy)
    lstm = lstm_compute(n_windows, T)
    overhead = _overhead_note(energy)

    snn_ops = snn["total_ac_ops"]
    lstm_ops = lstm["total_mac_ops"]
    # "Count everything" figure: fold the excluded overhead back in, both sides.
    snn_all = snn_ops + overhead["snn_dense_overhead_ops_approx"]
    lstm_all = lstm_ops + overhead["lstm_elementwise_overhead_ops_approx"]

    return {
        "phase": "7.2",
        "test_region": "W2 (held-out; 110 windows x 24 steps)",
        "n_test_windows": n_windows,
        "window_len": T,
        "snn": snn,
        "lstm": lstm,
        "headline_synaptic_ops": {
            "snn_ac_ops": snn_ops,
            "lstm_mac_ops": lstm_ops,
            "lstm_over_snn": lstm_ops / snn_ops,
            "interpretation": (f"the SNN performs ~{lstm_ops / snn_ops:.1f}x fewer "
                               "synaptic operations than the LSTM on the same test "
                               "stream (raw op count, AC vs MAC counted 1:1)"),
        },
        "excluded_overhead": overhead,
        "count_everything_check": {
            "snn_all_ops_approx": snn_all,
            "lstm_all_ops_approx": lstm_all,
            "lstm_over_snn_approx": lstm_all / snn_all,
            "note": ("if the excluded per-neuron/elementwise overhead is folded "
                     "back in on both sides, the gap narrows -- reported honestly, "
                     "not hidden. The synaptic-op idealization holds better at "
                     "larger scale where synapses dominate."),
        },
        "honesty": [
            "The op ratio is MUCH smaller than the '98% input-silence / 72.8% "
            "overall-silence' headline from 7.1 might suggest. Reason: the silent "
            "delta encoder contributes almost no compute (fc1 = 1.6% of SNN ops), "
            "so '% of spike slots silent' is NOT a compute-savings number. The op "
            "budget lives in the dense middle projection (fc2).",
            "Where the spikes are is NOT where the compute is. Layer2 emits the "
            "MOST spikes (25,047, the majority) but only 12.5% of the ops, because "
            "its fan-out is 1. fc2 dominates (~86% of ops), driven by layer1's "
            "10,715 spikes into 16 neurons. Fan-out flips the ranking -- so "
            "layer2's density matters less for OPS than its raw spike count did.",
            "AC and MAC are counted 1:1 here, which understates the SNN's ENERGY "
            "lead (a MAC costs more than an AC). That per-op energy weighting is "
            "7.3, deliberately not applied to this raw count.",
        ],
    }


def save_compute(comp: dict, path: Path = COMPUTE_PATH) -> None:
    """Write the 7.2 compute-estimate artifact to JSON."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(comp, f, indent=2)


def print_compute(comp: dict) -> None:
    """Render the 7.2 compute comparison as aligned tables + honest framing."""
    snn, lstm = comp["snn"], comp["lstm"]
    print("=== 7.2 Compute estimate: SNN event-driven ACs vs LSTM dense MACs ===")
    print(f"test stream  : {comp['n_test_windows']} windows x "
          f"{comp['window_len']} steps")
    print()

    # --- where the SNN's ops actually go (weighted by real spike volume) ---
    print("SNN synaptic ops (AC = one add per spike per fan-out synapse):")
    hdr = (f"  {'projection':<15} {'spikes':>8} {'fan-out':>8} {'AC ops':>10} "
           f"{'% of ops':>9}")
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for name, p in snn["projections"].items():
        print(f"  {name:<15} {p['driven_by_spikes']:>8} {p['fan_out']:>8} "
              f"{p['ac_ops']:>10} {p['pct_of_ops']:>8.1f}%")
    print("  " + "-" * (len(hdr) - 2))
    print(f"  {'TOTAL':<15} {'':>8} {'':>8} {snn['total_ac_ops']:>10}")
    print(f"  event-driven sparsity speedup vs a dense version of the same SNN: "
          f"{snn['sparsity_speedup_vs_dense_snn']:.2f}x "
          f"({snn['dense_ref_ops']:,} -> {snn['total_ac_ops']:,} ACs)")
    print()

    # --- LSTM dense MACs ---
    print("LSTM synaptic ops (MAC = dense multiply-accumulate, every step):")
    print(f"  {lstm['macs_per_step']} MACs/step "
          f"(W_ih {lstm['gate_breakdown']['W_ih']} + W_hh "
          f"{lstm['gate_breakdown']['W_hh']}) x {lstm['steps_per_window']} steps "
          f"+ {lstm['head_macs_per_window']} head = "
          f"{lstm['ops_per_window']:,} MACs/window")
    print(f"  paid every timestep regardless of activity -> "
          f"{lstm['total_mac_ops']:,} MACs total")
    print()

    # --- headline ---
    h = comp["headline_synaptic_ops"]
    print("--- headline (synaptic operations, raw count) ---")
    print(f"  SNN  : {h['snn_ac_ops']:>10,} ACs   ({snn['ops_per_window']:,.0f}/window)")
    print(f"  LSTM : {h['lstm_mac_ops']:>10,} MACs  ({lstm['ops_per_window']:,}/window)")
    print(f"  ratio: SNN does ~{h['lstm_over_snn']:.1f}x fewer synaptic ops.")
    print()

    # --- count-everything honesty check ---
    ce = comp["count_everything_check"]
    ov = comp["excluded_overhead"]
    print("--- honest 'count everything' check (approx, both sides) ---")
    print(f"  excluded SNN per-neuron overhead  ~ {ov['snn_dense_overhead_ops_approx']:,} ops")
    print(f"  excluded LSTM elementwise overhead ~ {ov['lstm_elementwise_overhead_ops_approx']:,} ops")
    print(f"  with overhead folded in: SNN ~{ce['snn_all_ops_approx']:,} vs "
          f"LSTM ~{ce['lstm_all_ops_approx']:,} -> ~{ce['lstm_over_snn_approx']:.1f}x "
          f"(the clean synaptic-op ratio is an idealization).")
    print()

    print("--- honest framing ---")
    for para in comp["honesty"]:
        print(f"* {para}")
        print()


# ============================================================================
# 7.3 -- Headline energy proxy: weight the op counts by per-op pJ
# ============================================================================
def energy_proxy(comp: dict) -> dict:
    """Turn the 7.2 op counts into a headline ENERGY estimate (labeled as such).

    Multiplies the SNN's accumulate count by E_AC and the LSTM's MAC count by
    E_MAC (literature-typical Horowitz 45 nm FP costs above). The headline rests
    on the STANDARD SNN-energy methodology -- count synaptic ops, weight AC vs MAC
    -- as used by the cited papers. We also report the honest count-everything
    variant so both the 7.0x and 2.6x op figures from 7.2 carry into energy terms.
    """
    hs = comp["headline_synaptic_ops"]
    snn_ac = hs["snn_ac_ops"]
    lstm_mac = hs["lstm_mac_ops"]
    op_ratio = hs["lstm_over_snn"]

    # --- headline: synaptic-op energy (standard methodology) ---
    snn_pj = snn_ac * E_AC_PJ
    lstm_pj = lstm_mac * E_MAC_PJ
    energy_ratio = lstm_pj / snn_pj
    per_op_ratio = E_MAC_PJ / E_AC_PJ

    # --- honest count-everything energy (carry forward 7.2's 2.6x op figure) ---
    # Charge the excluded per-neuron/elementwise overhead at the FP-add cost on
    # BOTH sides. Explicitly rough/optimistic-for-the-SNN: some SNN overhead ops
    # are multiplies (the membrane leak), which this floor prices as adds -> the
    # true count-everything ratio is a touch lower than this. Stated openly.
    ov = comp["excluded_overhead"]
    snn_all_pj = snn_pj + ov["snn_dense_overhead_ops_approx"] * E_AC_PJ
    lstm_all_pj = lstm_pj + ov["lstm_elementwise_overhead_ops_approx"] * E_AC_PJ
    energy_ratio_all = lstm_all_pj / snn_all_pj

    return {
        "phase": "7.3",
        "label": ("ENERGY ESTIMATE -- a proxy from literature-typical per-op costs "
                  "(Horowitz 2014, 45 nm, 32-bit float), NOT a measured hardware "
                  "result; counts arithmetic only, ignores memory/dataflow."),
        "per_op_cost_pJ": {
            "E_AC": E_AC_PJ, "E_MAC": E_MAC_PJ,
            "ratio_MAC_over_AC": per_op_ratio,
            "source": ("Horowitz, ISSCC 2014 (45 nm, 32-bit FP add 0.9 pJ, "
                       "FP MAC 4.6 pJ); AC/MAC convention as in Sengupta 2019, "
                       "Rathi & Roy 2021"),
        },
        "headline_synaptic_op_basis": {
            "snn_energy_pJ": snn_pj,
            "lstm_energy_pJ": lstm_pj,
            "snn_energy_uJ": snn_pj / 1e6,
            "lstm_energy_uJ": lstm_pj / 1e6,
            "lstm_over_snn": energy_ratio,
            "decomposition": (f"{op_ratio:.1f}x fewer ops  x  {per_op_ratio:.1f}x "
                              f"cheaper per op  =  ~{energy_ratio:.0f}x less energy"),
            "op_count_ratio": op_ratio,
        },
        "count_everything_basis": {
            "snn_energy_pJ_approx": snn_all_pj,
            "lstm_energy_pJ_approx": lstm_all_pj,
            "lstm_over_snn_approx": energy_ratio_all,
            "op_count_ratio": comp["count_everything_check"]["lstm_over_snn_approx"],
            "note": ("rough; overhead priced at E_AC on both sides (a floor that "
                     "slightly flatters the SNN). Included so the 2.6x op figure "
                     "carries into energy terms."),
        },
        "bottom_line": (
            f"Headline energy proxy: the SNN uses roughly ~{energy_ratio:.0f}x less "
            f"energy than the LSTM on the standard synaptic-op basis "
            f"({snn_pj/1e6:.2f} uJ vs {lstm_pj/1e6:.2f} uJ over the test stream), "
            f"narrowing to ~{energy_ratio_all:.0f}x if all arithmetic is counted. "
            "Both are estimates from literature-typical per-op costs, not measured."),
    }


def print_energy_proxy(ep: dict) -> None:
    """Render the 7.3 energy proxy with its cost basis and honest bounds."""
    c = ep["per_op_cost_pJ"]
    h = ep["headline_synaptic_op_basis"]
    ce = ep["count_everything_basis"]
    print("=== 7.3 Headline ENERGY proxy (estimate, literature-typical per-op cost) ===")
    print(f"per-op cost  : E_AC = {c['E_AC']} pJ (FP add), "
          f"E_MAC = {c['E_MAC']} pJ (FP MAC)  ->  {c['ratio_MAC_over_AC']:.1f}x per op")
    print(f"  source     : {c['source']}")
    print()
    print("--- headline (synaptic-op basis, standard SNN-energy methodology) ---")
    print(f"  SNN  : {h['snn_energy_pJ']:>12,.0f} pJ  ({h['snn_energy_uJ']:.3f} uJ)")
    print(f"  LSTM : {h['lstm_energy_pJ']:>12,.0f} pJ  ({h['lstm_energy_uJ']:.3f} uJ)")
    print(f"  ==>  SNN uses ~{h['lstm_over_snn']:.0f}x less energy")
    print(f"       ({h['decomposition']})")
    print()
    print("--- honest bound: count-everything basis (both 7.2 op figures kept) ---")
    print(f"  op-count advantage was 7.0x (synaptic) / "
          f"{ce['op_count_ratio']:.1f}x (count-everything); in ENERGY terms:")
    print(f"  SNN ~{ce['snn_energy_pJ_approx']:,.0f} pJ vs "
          f"LSTM ~{ce['lstm_energy_pJ_approx']:,.0f} pJ -> "
          f"~{ce['lstm_over_snn_approx']:.0f}x  ({ce['note']})")
    print()
    print("--- estimate caveat ---")
    print(f"  {ep['label']}")
    print()
    print(f"BOTTOM LINE: {ep['bottom_line']}")


def save_energy_proxy(ep: dict, path: Path = ENERGY_PROXY_PATH) -> None:
    """Write the 7.3 energy-proxy artifact to JSON."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(ep, f, indent=2)


def main() -> None:
    energy = snn_test_energy()
    save_energy(energy)
    print_energy(energy)
    print()
    _verify(energy)
    print()
    print(f"energy artifact saved: {ENERGY_PATH}")
    print()
    print("=" * 78)
    print()

    comp = compute_comparison()
    save_compute(comp)
    print_compute(comp)
    print(f"compute artifact saved: {COMPUTE_PATH}")
    print()
    print("=" * 78)
    print()

    ep = energy_proxy(comp)
    save_energy_proxy(ep)
    print_energy_proxy(ep)
    print(f"\nenergy-proxy artifact saved: {ENERGY_PROXY_PATH}")


if __name__ == "__main__":
    main()
