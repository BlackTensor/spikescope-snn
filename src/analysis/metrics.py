"""Consolidate the whole story into ``models/metrics.json`` (Phase 7.4).

--------------------------------------------------------------------------------
What this is
--------------------------------------------------------------------------------
The SINGLE SOURCE OF TRUTH the Phase 9 Streamlit app reads from. It gathers, in
one file, every headline number SpikeScope reports:

  * Detection quality (Phase 5.4 / 6.3 / 6.4) -- SNN vs LSTM on the held-out W2
    test stream: PR-AUC + precision/recall/F1 at the default and tuned operating
    points, plus the generalization (fit-W1 -> test-W2) view.
  * Energy / compute proxy (Phase 7.1 / 7.2 / 7.3) -- the trained SNN's spike
    activity and sparsity, the event-driven AC vs dense MAC op counts, and the
    per-op-cost-weighted energy estimate, kept on BOTH bases (synaptic-op and
    count-everything) with the citation and caveats.

--------------------------------------------------------------------------------
How it stays honest / consistent
--------------------------------------------------------------------------------
It does NOT hand-copy numbers. It re-runs the same analysis functions that
produced the per-task artifacts (``evaluate``, ``comparison_table``,
``snn_test_energy``, ``compute_comparison``, ``energy_proxy``), so everything in
``metrics.json`` is reproduced from the trained checkpoints, not transcribed.

Then :func:`sanity_check` re-loads the six individual JSONs written by 5.4 / 6.3 /
6.4 / 7.1 / 7.2 / 7.3 and asserts the consolidated values match them. If any
per-task artifact is stale (its source code changed since it was saved), this
FAILS LOUDLY -- so ``metrics.json`` can never silently contradict them.

    python -m src.analysis.metrics          # build + verify + write metrics.json
"""

from __future__ import annotations

import json
from pathlib import Path

from src.analysis.energy import (
    E_AC_PJ,
    E_MAC_PJ,
    compute_comparison,
    energy_proxy,
    snn_test_energy,
)
from src.analysis.evaluate import _param_count, comparison_table, evaluate

REPO_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = REPO_ROOT / "models"
METRICS_PATH = MODELS_DIR / "metrics.json"

# Small tolerance for the float cross-checks (values are recomputed by the same
# code, so they should match to well within this).
TOL = 1e-9


# ============================================================================
# Build
# ============================================================================
def _detection_block(ev: dict, params: int, generalization: dict) -> dict:
    """One model's detection results, from an ``evaluate`` dict + its params."""
    return {
        "params": params,
        "checkpoint": ev["checkpoint"],
        "pr_auc": ev["pr_auc"],
        "pr_auc_over_base_rate": ev["pr_auc"] / ev["base_rate"],
        "default": ev["default"],          # includes tp/fp/fn/tn + label + threshold
        "tuned": ev["tuned"],
        "generalization": generalization,  # fit-W1 -> test-W2 F1 (from 6.4)
    }


def build_metrics() -> dict:
    """Reproduce and assemble every headline number into one dict."""
    # --- detection (reproduces 5.4 / 6.3 / 6.4) ---
    snn_ev = evaluate("snn")
    lstm_ev = evaluate("lstm")
    comp_table = comparison_table()          # generalization + honest framing
    snn_gen = comp_table["models"]["snn"]["generalization"]
    lstm_gen = comp_table["models"]["lstm"]["generalization"]

    # --- energy / compute (reproduces 7.1 / 7.2 / 7.3) ---
    spike_activity = snn_test_energy()       # 7.1 per-layer spikes + sparsity
    comp = compute_comparison()              # 7.2 op counts (AC vs MAC)
    ep = energy_proxy(comp)                  # 7.3 per-op-weighted energy

    # Shared test-set facts (identical across every source by construction).
    assert snn_ev["n_test_windows"] == lstm_ev["n_test_windows"] == \
        spike_activity["n_test_windows"], "test-window count disagreement"
    base = snn_ev["base_rate"]

    metrics = {
        "schema_version": "1.0",
        "phase": "7.4",
        "project": "SpikeScope",
        "generated_by": "python -m src.analysis.metrics",
        "dataset": {
            "name": "NAB realAWSCloudwatch ec2_cpu_utilization_5f5533",
            "task": "point-wise anomaly detection on streaming univariate CPU telemetry",
        },
        "test_region": "W2 (held-out; never seen in training or model selection)",
        "n_test_windows": snn_ev["n_test_windows"],
        "n_test_positive_windows": snn_ev["n_test_positive_windows"],
        "base_rate": base,

        # ---------------- detection quality ----------------
        "detection": {
            "description": ("Held-out W2 detection quality. Two operating points: "
                            "'default' theta=0.5 (untouched baseline) and 'tuned' "
                            "theta = max-F1 on the FIT set only (never test). "
                            "PR-AUC is threshold-free."),
            "snn": _detection_block(snn_ev, _param_count("snn"), snn_gen),
            "lstm": _detection_block(lstm_ev, _param_count("lstm"), lstm_gen),
            "framing": comp_table["framing"],
        },

        # ---------------- energy / compute proxy ----------------
        "energy": {
            "description": ("Energy/compute proxy on the same W2 test stream. "
                            "SNN op = event-driven ACCUMULATE (spikes x fan-out); "
                            "LSTM op = dense MULTIPLY-ACCUMULATE every timestep. "
                            "Kept on TWO bases -- synaptic-op (standard method) and "
                            "count-everything (all arithmetic) -- both labeled."),
            "is_estimate": True,
            "estimate_label": ep["label"],
            "per_op_cost_pJ": ep["per_op_cost_pJ"],

            # 7.1 -- trained SNN spike activity + sparsity (SNN only; LSTM is dense)
            "snn_spike_activity": {
                "layers": spike_activity["layers"],
                "overall": spike_activity["overall"],
            },

            # 7.2 -- operation counts
            "op_counts": {
                "snn": comp["snn"],
                "lstm": comp["lstm"],
                "synaptic_op_basis": comp["headline_synaptic_ops"],
                "excluded_overhead": comp["excluded_overhead"],
                "count_everything_basis": comp["count_everything_check"],
                "framing": comp["honesty"],
            },

            # 7.3 -- per-op-weighted energy, BOTH bases (per user: keep both)
            "energy_proxy": {
                "synaptic_op_basis": {
                    "snn_energy_uJ": ep["headline_synaptic_op_basis"]["snn_energy_uJ"],
                    "lstm_energy_uJ": ep["headline_synaptic_op_basis"]["lstm_energy_uJ"],
                    "op_count_ratio_lstm_over_snn":
                        ep["headline_synaptic_op_basis"]["op_count_ratio"],
                    "energy_ratio_lstm_over_snn":
                        ep["headline_synaptic_op_basis"]["lstm_over_snn"],
                    "decomposition": ep["headline_synaptic_op_basis"]["decomposition"],
                    "basis": ("standard SNN-energy methodology: count synaptic ops, "
                              "weight AC vs MAC"),
                },
                "count_everything_basis": {
                    "snn_energy_pJ_approx":
                        ep["count_everything_basis"]["snn_energy_pJ_approx"],
                    "lstm_energy_pJ_approx":
                        ep["count_everything_basis"]["lstm_energy_pJ_approx"],
                    "op_count_ratio_lstm_over_snn":
                        ep["count_everything_basis"]["op_count_ratio"],
                    "energy_ratio_lstm_over_snn":
                        ep["count_everything_basis"]["lstm_over_snn_approx"],
                    "note": ep["count_everything_basis"]["note"],
                },
                "bottom_line": ep["bottom_line"],
            },

            "caveats": [
                "ESTIMATE only -- rests on literature-typical per-op costs "
                "(Horowitz ISSCC 2014, 45 nm, 32-bit float), NOT a measured "
                "hardware result.",
                "Counts ARITHMETIC only. It excludes MEMORY MOVEMENT / dataflow / "
                "control, which typically DOMINATE real system energy (a 32-bit "
                "DRAM read ~640 pJ is ~100x a MAC) -- Horowitz's own central point. "
                "So this reflects arithmetic intensity, not full-system energy.",
                "Two bases are reported and both matter: ~7.0x fewer ops / ~36x "
                "less energy on the synaptic-op basis, narrowing to ~2.6x ops / "
                "~11x energy if all per-neuron overhead is counted. Never quote "
                "only the larger figure.",
                "The '72.8% of spike slots silent' sparsity headline is NOT a "
                "compute-savings number: the silent encoder is only ~1.6% of the "
                "SNN's ops; compute concentrates in the dense fc2 projection.",
            ],
        },

        # ---------------- provenance ----------------
        "provenance": {
            "note": ("Rebuilt from the trained checkpoints by the analysis "
                     "functions, then cross-checked against these per-task "
                     "artifacts (see sanity_check)."),
            "detection.snn": "models/snn_test_metrics.json (5.4)",
            "detection.lstm": "models/lstm_test_metrics.json (6.3)",
            "detection.framing": "models/detection_comparison.json (6.4)",
            "energy.snn_spike_activity": "models/snn_energy.json (7.1)",
            "energy.op_counts": "models/compute_estimate.json (7.2)",
            "energy.energy_proxy": "models/energy_proxy.json (7.3)",
            "checkpoints": ["models/snn.pth", "models/lstm.pth"],
        },
    }
    return metrics


# ============================================================================
# Sanity check against the individual per-task JSONs
# ============================================================================
def _load(name: str) -> dict:
    with open(MODELS_DIR / name, "r", encoding="utf-8") as f:
        return json.load(f)


def _close(a: float, b: float) -> bool:
    return abs(float(a) - float(b)) <= TOL


def sanity_check(m: dict) -> list[str]:
    """Assert the consolidated metrics match every per-task JSON on disk.

    Raises AssertionError (with a specific message) on any mismatch, so a stale
    per-task artifact blocks the build. Returns the list of checks that passed.
    """
    passed: list[str] = []

    def check(name: str, cond: bool) -> None:
        assert cond, f"metrics.json contradicts {name}"
        passed.append(name)

    snn_d = m["detection"]["snn"]
    lstm_d = m["detection"]["lstm"]
    en = m["energy"]

    # --- 5.4 SNN detection ---
    j = _load("snn_test_metrics.json")
    check("snn_test_metrics.json: pr_auc", _close(snn_d["pr_auc"], j["pr_auc"]))
    check("snn_test_metrics.json: default F1", _close(snn_d["default"]["f1"], j["default"]["f1"]))
    check("snn_test_metrics.json: tuned threshold",
          _close(snn_d["tuned"]["threshold"], j["tuned"]["threshold"]))
    check("snn_test_metrics.json: tuned tp/fp/fn/tn",
          (snn_d["tuned"]["tp"], snn_d["tuned"]["fp"], snn_d["tuned"]["fn"], snn_d["tuned"]["tn"])
          == (j["tuned"]["tp"], j["tuned"]["fp"], j["tuned"]["fn"], j["tuned"]["tn"]))

    # --- 6.3 LSTM detection ---
    j = _load("lstm_test_metrics.json")
    check("lstm_test_metrics.json: pr_auc", _close(lstm_d["pr_auc"], j["pr_auc"]))
    check("lstm_test_metrics.json: default F1", _close(lstm_d["default"]["f1"], j["default"]["f1"]))
    check("lstm_test_metrics.json: tuned F1", _close(lstm_d["tuned"]["f1"], j["tuned"]["f1"]))

    # --- 6.4 comparison / generalization ---
    j = _load("detection_comparison.json")
    check("detection_comparison.json: snn pr_auc",
          _close(snn_d["pr_auc"], j["models"]["snn"]["pr_auc"]))
    check("detection_comparison.json: lstm pr_auc",
          _close(lstm_d["pr_auc"], j["models"]["lstm"]["pr_auc"]))
    check("detection_comparison.json: snn generalization gap",
          _close(snn_d["generalization"]["gap"], j["models"]["snn"]["generalization"]["gap"]))
    check("detection_comparison.json: lstm generalization gap",
          _close(lstm_d["generalization"]["gap"], j["models"]["lstm"]["generalization"]["gap"]))
    check("detection_comparison.json: params",
          snn_d["params"] == j["models"]["snn"]["params"]
          and lstm_d["params"] == j["models"]["lstm"]["params"])

    # --- 7.1 SNN spike activity ---
    j = _load("snn_energy.json")
    sa = en["snn_spike_activity"]
    check("snn_energy.json: overall total spikes",
          sa["overall"]["total_spikes"] == j["overall"]["total_spikes"])
    check("snn_energy.json: overall density",
          _close(sa["overall"]["density"], j["overall"]["density"]))
    for L in ("input", "layer1", "layer2"):
        check(f"snn_energy.json: {L} total spikes",
              sa["layers"][L]["total_spikes"] == j["layers"][L]["total_spikes"])

    # --- 7.2 op counts ---
    j = _load("compute_estimate.json")
    oc = en["op_counts"]
    check("compute_estimate.json: snn AC ops",
          oc["synaptic_op_basis"]["snn_ac_ops"] == j["headline_synaptic_ops"]["snn_ac_ops"])
    check("compute_estimate.json: lstm MAC ops",
          oc["synaptic_op_basis"]["lstm_mac_ops"] == j["headline_synaptic_ops"]["lstm_mac_ops"])
    check("compute_estimate.json: synaptic op ratio",
          _close(oc["synaptic_op_basis"]["lstm_over_snn"], j["headline_synaptic_ops"]["lstm_over_snn"]))
    check("compute_estimate.json: count-everything op ratio",
          _close(oc["count_everything_basis"]["lstm_over_snn_approx"],
                 j["count_everything_check"]["lstm_over_snn_approx"]))

    # --- 7.3 energy proxy ---
    j = _load("energy_proxy.json")
    epx = en["energy_proxy"]
    check("energy_proxy.json: synaptic-op energy ratio",
          _close(epx["synaptic_op_basis"]["energy_ratio_lstm_over_snn"],
                 j["headline_synaptic_op_basis"]["lstm_over_snn"]))
    check("energy_proxy.json: snn energy uJ",
          _close(epx["synaptic_op_basis"]["snn_energy_uJ"],
                 j["headline_synaptic_op_basis"]["snn_energy_uJ"]))
    check("energy_proxy.json: count-everything energy ratio",
          _close(epx["count_everything_basis"]["energy_ratio_lstm_over_snn"],
                 j["count_everything_basis"]["lstm_over_snn_approx"]))
    check("energy_proxy.json: per-op costs",
          _close(en["per_op_cost_pJ"]["E_AC"], E_AC_PJ)
          and _close(en["per_op_cost_pJ"]["E_MAC"], E_MAC_PJ)
          and _close(j["per_op_cost_pJ"]["E_AC"], E_AC_PJ))

    # --- internal self-consistency of metrics.json ---
    check("internal: base_rate == positives / windows",
          _close(m["base_rate"], m["n_test_positive_windows"] / m["n_test_windows"]))
    check("internal: energy decomposition (op x per-op ~ energy ratio)",
          _close(epx["synaptic_op_basis"]["op_count_ratio_lstm_over_snn"]
                 * (E_MAC_PJ / E_AC_PJ),
                 epx["synaptic_op_basis"]["energy_ratio_lstm_over_snn"]))
    return passed


def save_metrics(m: dict, path: Path = METRICS_PATH) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(m, f, indent=2)


def main() -> None:
    print("=== 7.4 Consolidate detection + energy into models/metrics.json ===")
    m = build_metrics()

    print("Sanity-checking against per-task JSONs (5.4 / 6.3 / 6.4 / 7.1 / 7.2 / 7.3)...")
    passed = sanity_check(m)
    for name in passed:
        print(f"  OK  {name}")
    print(f"\nALL {len(passed)} cross-checks passed -- no contradictions.\n")

    save_metrics(m)

    # Headline recap so a human can eyeball the consolidated numbers.
    snn = m["detection"]["snn"]
    lstm = m["detection"]["lstm"]
    e = m["energy"]["energy_proxy"]
    print("--- consolidated headline numbers ---")
    print(f"test stream : {m['n_test_windows']} windows, "
          f"{m['n_test_positive_windows']} positive (base rate {m['base_rate']:.3f})")
    print(f"detection   : SNN PR-AUC {snn['pr_auc']:.4f} (tuned F1 {snn['tuned']['f1']:.3f}) | "
          f"LSTM PR-AUC {lstm['pr_auc']:.4f} (tuned F1 {lstm['tuned']['f1']:.3f})")
    print(f"energy(syn) : SNN {e['synaptic_op_basis']['snn_energy_uJ']:.3f} uJ vs "
          f"LSTM {e['synaptic_op_basis']['lstm_energy_uJ']:.3f} uJ  -> "
          f"~{e['synaptic_op_basis']['energy_ratio_lstm_over_snn']:.0f}x "
          f"(ops ~{e['synaptic_op_basis']['op_count_ratio_lstm_over_snn']:.1f}x)")
    print(f"energy(all) : ~{e['count_everything_basis']['energy_ratio_lstm_over_snn']:.0f}x "
          f"(ops ~{e['count_everything_basis']['op_count_ratio_lstm_over_snn']:.1f}x)  "
          "[count-everything basis]")
    print(f"\nmetrics written: {METRICS_PATH}")


if __name__ == "__main__":
    main()
