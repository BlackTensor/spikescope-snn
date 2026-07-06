"""Leaky Integrate-and-Fire (LIF) neuron, from scratch.

This is the computational primitive of the whole project. A LIF neuron holds a
scalar **membrane potential** that (a) *integrates* incoming current, (b) *leaks*
that charge away over time, and (c) *fires a spike and resets* whenever the
potential crosses a threshold. It is the simplest model that still captures the
two properties SpikeScope needs: temporal integration (evidence accumulates
across timesteps) and event-driven output (it is silent unless driven).

--------------------------------------------------------------------------------
Discrete-time dynamics (one step)
--------------------------------------------------------------------------------
Let ``v`` be the membrane potential, ``I_t`` the input current at step ``t``,
``decay`` the leak factor in [0, 1), and ``thr`` the firing threshold:

    v      <- decay * v + I_t            # (1) leak the old charge, then integrate
    s      <- 1 if v >= thr else 0       # (2) fire a spike on threshold crossing
    v      <- v - s * thr                # (3) reset (subtract-reset, default)

* **Leak.** ``decay`` is the fraction of potential retained per step. With no
  input the potential decays geometrically, ``v_{t} = decay * v_{t-1}`` -> a
  discrete exponential with time constant ``tau = -1 / ln(decay)`` steps. Leak is
  what makes the neuron *forget*: old evidence fades, so only recent, sustained
  drive accumulates enough to fire. ``decay = 0.9`` (tau ~ 9.5 steps ~ 48 min at
  this data's 5-min sampling) is the default.
* **Threshold + spike.** The crossing ``v >= thr`` is a hard step, so the spike
  is emitted through :func:`src.models.surrogate.spike` -- forward is the exact
  step, backward is the smooth surrogate gradient from task 4.1. That is the one
  non-linearity in the neuron and the only place gradients need help.
* **Reset.** Default is **subtract-reset** (``v <- v - thr`` on a spike): the
  excess above threshold is carried over, which preserves information about how
  hard the neuron was driven and is standard for surrogate-gradient SNNs. A
  **zero-reset** (``v <- 0`` on a spike) is available via ``reset="zero"``.

--------------------------------------------------------------------------------
Design
--------------------------------------------------------------------------------
An ``nn.Module`` with **no learnable parameters** -- ``decay`` and ``thr`` are
fixed buffers (the *weights* that feed current into the neurons live in the
surrounding linear layers, added in ``snn.py`` at task 4.3). It exposes:

  * :meth:`step`     -- one timestep given ``(I_t, v_prev)``; the SNN will call
                        this in its own time loop and thread state between layers.
  * :meth:`forward`  -- convenience loop over a whole sequence, returning the
                        spike train and (optionally) the membrane trace.

Shapes are batch-first and shape-agnostic in the "neuron" dimensions:
    forward input  I : (B, T, *N)      B batch, T time, *N any neuron shape
    forward output   : spikes (B, T, *N)  [+ membrane (B, T, *N) if requested]
The membrane trace records the **pre-reset** potential (the value that actually
crossed threshold), so a plot shows the classic integrate-to-threshold sawtooth.

    python -m src.models.lif        # toy-current dynamics test + assets/lif_dynamics.png
"""

from __future__ import annotations

import torch
import torch.nn as nn

from pathlib import Path

from src.models.surrogate import SURROGATE_BETA, spike

# Defaults. decay=0.9 -> tau ~ 9.5 steps; threshold in the same units as the
# integrated current. Both revisited in Phase 5 if training needs it.
LIF_DECAY = 0.9
LIF_THRESHOLD = 1.0


class LIF(nn.Module):
    """A layer of independent LIF neurons (element-wise dynamics).

    Args:
        decay: leak factor in [0, 1). Fraction of membrane potential retained
            each step; larger = longer memory.
        threshold: firing threshold (> 0), in integrated-current units.
        beta: surrogate-gradient sharpness passed to :func:`spike`.
        reset: "subtract" (v -= thr on spike, default) or "zero" (v = 0 on spike).
    """

    def __init__(
        self,
        decay: float = LIF_DECAY,
        threshold: float = LIF_THRESHOLD,
        beta: float = SURROGATE_BETA,
        reset: str = "subtract",
    ) -> None:
        super().__init__()
        if not 0.0 <= decay < 1.0:
            raise ValueError(f"decay must be in [0, 1), got {decay}")
        if threshold <= 0:
            raise ValueError(f"threshold must be > 0, got {threshold}")
        if reset not in ("subtract", "zero"):
            raise ValueError(f"reset must be 'subtract' or 'zero', got {reset!r}")
        # Non-learnable constants -> buffers (move with .to(device), not trained).
        self.register_buffer("decay", torch.tensor(float(decay)))
        self.register_buffer("threshold", torch.tensor(float(threshold)))
        self.beta = float(beta)
        self.reset = reset

    def step(
        self, I_t: torch.Tensor, v_prev: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Advance one timestep.

        Args:
            I_t: input current this step, any shape.
            v_prev: membrane potential carried from the previous step (post-reset),
                same shape as ``I_t``.

        Returns:
            (s, v_pre, v_post):
              s      -- spikes this step (0/1, surrogate grad on backward),
              v_pre  -- membrane AFTER integration but BEFORE reset (what crossed
                        threshold; use this for plotting/recording),
              v_post -- membrane AFTER reset, to carry into the next step.
        """
        v_pre = self.decay * v_prev + I_t          # (1) leak then integrate
        s = spike(v_pre - self.threshold, self.beta)  # (2) fire (surrogate step)
        if self.reset == "subtract":
            v_post = v_pre - s * self.threshold    # (3a) subtract-reset
        else:
            v_post = v_pre * (1.0 - s)             # (3b) zero-reset
        return s, v_pre, v_post

    def forward(
        self, I: torch.Tensor, return_mem: bool = False
    ):
        """Run the neuron over a full sequence.

        Args:
            I: input current of shape (B, T, *N); time is axis 1.
            return_mem: if True, also return the pre-reset membrane trace.

        Returns:
            spikes (B, T, *N), or (spikes, membrane) if ``return_mem``.
        """
        if I.dim() < 2:
            raise ValueError("I must be at least (B, T); time is axis 1")
        B, T = I.shape[0], I.shape[1]
        neuron_shape = I.shape[2:]
        v = torch.zeros((B, *neuron_shape), dtype=I.dtype, device=I.device)

        spikes = torch.empty_like(I)
        mem = torch.empty_like(I) if return_mem else None
        for t in range(T):
            s, v_pre, v = self.step(I[:, t], v)
            spikes[:, t] = s
            if return_mem:
                mem[:, t] = v_pre
        return (spikes, mem) if return_mem else spikes

    def extra_repr(self) -> str:
        return (f"decay={self.decay.item():.3f}, threshold={self.threshold.item():.3f}, "
                f"beta={self.beta}, reset={self.reset}")


# ----------------------------------------------------------------------------
# Toy-current test + visualization (run: python -m src.models.lif)
# ----------------------------------------------------------------------------
def _plot(scenarios) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Dark-technical palette (matches the locked app aesthetic; no emojis).
    BG, FG, GRID = "#0e1117", "#c9d1d9", "#30363d"
    CURRENT, MEM, THR, SPK = "#8b949e", "#58a6ff", "#f0883e", "#f85149"

    assets = Path(__file__).resolve().parents[2] / "assets"
    assets.mkdir(exist_ok=True)

    fig, axes = plt.subplots(len(scenarios), 1, figsize=(12, 9), facecolor=BG)
    for ax, sc in zip(axes, scenarios):
        t = range(len(sc["I"]))
        ax.set_facecolor(BG)
        ax.step(t, sc["I"], where="post", color=CURRENT, lw=0.9, alpha=0.8,
                label="input current I")
        ax.plot(t, sc["mem"], color=MEM, lw=1.4, label="membrane v (pre-reset)")
        ax.axhline(sc["thr"], color=THR, lw=1.0, ls="--", label="threshold")
        spk_t = [i for i, s in enumerate(sc["spk"]) if s > 0.5]
        ax.vlines(spk_t, sc["thr"], sc["thr"] + 0.5, color=SPK, lw=1.6)
        ax.scatter(spk_t, [sc["thr"] + 0.5] * len(spk_t), color=SPK, s=18,
                   marker="v", label="spike")
        ax.set_title(sc["title"], color=FG, fontsize=10, loc="left", pad=4)
        ax.set_ylabel("potential", color=FG, fontsize=9)
        ax.tick_params(colors=FG, labelsize=8)
        for sp in ax.spines.values():
            sp.set_color(GRID)
        ax.grid(True, color=GRID, lw=0.4, alpha=0.4)
        ax.legend(loc="upper right", fontsize=7.5, facecolor=BG, edgecolor=GRID,
                  labelcolor=FG, framealpha=0.9)
    axes[-1].set_xlabel("timestep", color=FG, fontsize=9)
    fig.suptitle("Phase 4.2  LIF neuron dynamics on toy currents "
                 "(integrate - leak - threshold - reset)", color=FG, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out = assets / "lif_dynamics.png"
    fig.savefig(out, dpi=130, facecolor=BG, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    torch.manual_seed(0)
    print("=== 4.2 LIF neuron (from scratch) ===")
    lif = LIF()  # decay=0.9, threshold=1.0, subtract-reset
    print(f"neuron: {lif.extra_repr()}")
    print()

    thr = LIF_THRESHOLD
    decay = LIF_DECAY

    # --- Scenario A: constant drive -> regular integrate-and-fire ----------
    T = 60
    I_a = torch.full((1, T, 1), 0.35)
    spk_a, mem_a = lif(I_a, return_mem=True)
    n_a = int(spk_a.sum())
    print("--- (A) constant current 0.35 -> regular spiking ---")
    print(f"spikes fired : {n_a} over {T} steps")
    assert n_a > 0, "constant supra-threshold drive should produce spikes"
    # Every recorded spike coincides with a pre-reset membrane >= threshold.
    fired = spk_a[0, :, 0] > 0.5
    assert torch.all(mem_a[0, fired, 0] >= thr - 1e-6), "spike without crossing threshold"
    # No spurious spikes: every below-threshold step is silent.
    below = mem_a[0, :, 0] < thr - 1e-6
    assert torch.all(spk_a[0, below, 0] < 0.5), "spike emitted below threshold"
    print("PASS: spikes occur exactly on threshold crossings, none below.")
    print()

    # --- Scenario B: sub-threshold impulse -> pure exponential leak --------
    I_b = torch.zeros((1, T, 1))
    I_b[0, 5, 0] = 0.7                       # single impulse below threshold
    spk_b, mem_b = lif(I_b, return_mem=True)
    print("--- (B) sub-threshold impulse -> leak, no firing ---")
    assert int(spk_b.sum()) == 0, "sub-threshold impulse must not fire"
    # After the impulse, v[t+1] == decay * v[t] (geometric decay = the leak).
    v = mem_b[0, :, 0]
    ratios = (v[7:15] / v[6:14]).tolist()    # steps strictly after the impulse
    print(f"peak v after impulse : {v[5].item():.3f}  (threshold {thr})")
    print(f"decay ratios v[t+1]/v[t] : {[round(r,4) for r in ratios]}")
    assert all(abs(r - decay) < 1e-4 for r in ratios), "leak ratio != decay"
    print(f"PASS: no spike; membrane decays geometrically at exactly {decay}.")
    print()

    # --- Scenario C: intensity -> rate (stronger current fires more) -------
    I_lo = torch.full((1, T, 1), 0.15)
    I_hi = torch.full((1, T, 1), 0.40)
    n_lo = int(lif(I_lo).sum())
    n_hi = int(lif(I_hi).sum())
    print("--- (C) intensity coding: stronger drive -> more spikes ---")
    print(f"current 0.15 -> {n_lo} spikes;  current 0.40 -> {n_hi} spikes")
    assert n_hi > n_lo, "higher current should fire more often"
    print("PASS: firing rate increases with input current.")
    print()

    # --- Batch + shape contract + gradient flow ----------------------------
    I_batch = (torch.randn(8, T, 4) * 0.2 + 0.3).requires_grad_(True)  # leaf tensor
    spk_batch = lif(I_batch)
    print("--- shapes + gradient ---")
    print(f"input  {tuple(I_batch.shape)} -> spikes {tuple(spk_batch.shape)}")
    assert spk_batch.shape == I_batch.shape, "output shape must match input"
    assert set(spk_batch.detach().unique().tolist()) <= {0.0, 1.0}, "non-binary spikes"
    spk_batch.sum().backward()               # gradient flows via the surrogate
    assert I_batch.grad is not None and torch.any(I_batch.grad != 0), \
        "no gradient reached the input (surrogate not wired through LIF)"
    print("PASS: (8,60,4)->(8,60,4), binary spikes, gradient flows to input.")
    print()

    scenarios = [
        {"title": "(A) constant current 0.35  ->  regular integrate-and-fire "
                  f"({n_a} spikes)",
         "I": I_a[0, :, 0].tolist(), "mem": mem_a[0, :, 0].tolist(),
         "spk": spk_a[0, :, 0].tolist(), "thr": thr},
        {"title": "(B) sub-threshold impulse (0.7 at t=5)  ->  exponential leak, "
                  "no firing",
         "I": I_b[0, :, 0].tolist(), "mem": mem_b[0, :, 0].tolist(),
         "spk": spk_b[0, :, 0].tolist(), "thr": thr},
        {"title": "(C) stronger constant current 0.40  ->  faster firing "
                  f"({n_hi} spikes)",
         "I": I_hi[0, :, 0].tolist(),
         "mem": lif(I_hi, return_mem=True)[1][0, :, 0].tolist(),
         "spk": lif(I_hi)[0, :, 0].tolist(), "thr": thr},
    ]
    out = _plot(scenarios)
    print(f"saved plot        : {out}")
    print("ALL LIF TESTS PASSED.")


if __name__ == "__main__":
    main()
