"""Surrogate-gradient spike function, from scratch.

--------------------------------------------------------------------------------
The problem this solves
--------------------------------------------------------------------------------
A spiking neuron fires when its membrane potential crosses a threshold. The
firing operation is a Heaviside step:

    spike(v) = 1 if v >= 0 else 0        (v = membrane_potential - threshold)

The step is exactly what we want on the FORWARD pass -- a spike is a hard,
binary, all-or-nothing event; there is no such thing as "0.3 of a spike". But
its derivative is zero everywhere except at v = 0 (where it is undefined /
infinite). If we backpropagate through the true step, every weight gets a
gradient of zero and the network never learns. This is *the* central obstacle to
training SNNs with gradient descent.

The **surrogate gradient** trick (Neftci, Mostafa & Zenke, 2019) resolves it by
decoupling the two passes:

    forward  : the exact hard step        (so inference/behaviour is a real SNN)
    backward : a smooth, bounded, bump-shaped function of v that stands in for
               the step's derivative     (so gradients actually flow)

We implement this as a custom ``torch.autograd.Function`` because that is the one
place PyTorch lets us override the backward pass independently of the forward.

--------------------------------------------------------------------------------
Which surrogate, and why: fast-sigmoid / "SuperSpike"
--------------------------------------------------------------------------------
We use the fast-sigmoid surrogate derivative from Zenke & Ganguli's SuperSpike
(2018):

    surrogate'(v) = 1 / (beta * |v| + 1) ** 2

It is a smooth bump centred on the threshold: it equals 1 at v = 0 and decays
symmetrically toward 0 as the membrane moves away from threshold in either
direction. Chosen over the alternatives (rectangular/boxcar, and the arctan
surrogate ``(alpha/2) / (1 + (pi/2 * alpha * v)**2)`` used as SpikingJelly's
default) for three reasons:

  1. **Foundational & standard.** SuperSpike is the reference surrogate for
     gradient-based SNN training; using it keeps this project's core honest and
     recognizable rather than idiosyncratic.
  2. **Cheapest to compute.** It uses only an absolute value, a multiply and a
     square -- no exp, no arctan, no transcendental call. That is thematically
     consistent with an energy-efficiency project: even our training math is
     lightweight. (The gradient only exists at train time and does not touch the
     event-driven inference story, but the aesthetic still fits.)
  3. **Well-behaved gradient.** Bounded to (0, 1], strictly positive everywhere
     (no dead zone -- a neuron sitting slightly off threshold still receives a
     usable gradient), symmetric, and monotonically decreasing in |v|, so the
     learning signal is strongest exactly where a small change in v would flip
     the spike. Its polynomial (~1/v^2) tails keep a faint gradient alive even
     for neurons that are currently far from firing.

``beta`` controls the sharpness: larger beta -> a narrower, taller-relative bump
that hugs the threshold more tightly (closer to the true step, but a smaller
window of neurons receives gradient). We default to ``beta = 5.0``, giving a
gradient window of roughly +/- 0.5 (in the z-score membrane units this project
uses) around threshold -- wide enough that neurons a little short of firing
still learn. This is a training hyper-parameter, provisional here and revisited
in Phase 5 if training stalls.

--------------------------------------------------------------------------------
Convention / shapes
--------------------------------------------------------------------------------
The input ``v`` is the *already-shifted* membrane potential, i.e.
``membrane - threshold``, so the neuron fires exactly when ``v >= 0``. The LIF
layer (task 4.2) computes this shift and calls ``spike(v)``. Shape is arbitrary
and preserved elementwise: output has the same shape as ``v``, dtype float
(values exactly 0.0 / 1.0 so spikes can be summed and matmul'd downstream).

    python -m src.models.surrogate      # unit tests: hard forward, smooth backward
"""

from __future__ import annotations

import torch

# Surrogate sharpness (see module docstring). Provisional; revisit in Phase 5.
SURROGATE_BETA = 5.0


def surrogate_grad(v: torch.Tensor, beta: float = SURROGATE_BETA) -> torch.Tensor:
    """The surrogate derivative itself: ``1 / (beta*|v| + 1)**2``.

    Exposed as a plain (differentiable-free) function so it can be plotted and
    unit-tested independently of the autograd machinery. This is the smooth bump
    that replaces the Heaviside step's derivative on the backward pass. Peaks at
    1.0 when ``v == 0`` (at threshold) and decays symmetrically toward 0.
    """
    return 1.0 / (beta * v.abs() + 1.0) ** 2


class SpikeFunction(torch.autograd.Function):
    """Hard-threshold spike on the forward pass, fast-sigmoid surrogate on the
    backward pass.

    forward(v)  -> (v >= 0) as 0.0/1.0     (exact, non-differentiable Heaviside)
    backward    -> grad_output * surrogate_grad(v, beta)

    ``beta`` is passed as a non-tensor argument; its gradient slot returns None.
    """

    @staticmethod
    def forward(ctx, v: torch.Tensor, beta: float) -> torch.Tensor:
        ctx.save_for_backward(v)
        ctx.beta = float(beta)
        # Hard spike. .to(v.dtype) yields exactly 0.0 / 1.0 (no soft values).
        return (v >= 0).to(v.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (v,) = ctx.saved_tensors
        # Smooth surrogate standing in for the (degenerate) step derivative.
        sg = 1.0 / (ctx.beta * v.abs() + 1.0) ** 2
        # None: beta is a hyper-parameter, not a learnable input, so no gradient.
        return grad_output * sg, None


def spike(v: torch.Tensor, beta: float = SURROGATE_BETA) -> torch.Tensor:
    """Fire a spike where the shifted membrane ``v = membrane - threshold`` is
    >= 0, with a surrogate gradient on the backward pass. This is the single
    entry point the LIF layer and SNN use; they never touch ``SpikeFunction``
    directly."""
    return SpikeFunction.apply(v, beta)


# ----------------------------------------------------------------------------
# Unit tests / verification (run: python -m src.models.surrogate)
# ----------------------------------------------------------------------------
def main() -> None:
    torch.manual_seed(0)

    print("=== 4.1 Surrogate-gradient spike function ===")
    print(f"surrogate: fast-sigmoid / SuperSpike, 1/(beta*|v|+1)^2, "
          f"beta={SURROGATE_BETA}")
    print()

    # --- (1) FORWARD is a hard, exact 0/1 Heaviside -------------------------
    v = torch.tensor([-2.0, -0.5, -1e-9, 0.0, 1e-9, 0.5, 2.0], requires_grad=True)
    s = spike(v)
    expected = torch.tensor([0., 0., 0., 1., 1., 1., 1.])   # fires exactly at v>=0
    print("--- (1) forward = hard spike ---")
    print(f"v      : {v.detach().tolist()}")
    print(f"spike  : {s.detach().tolist()}")
    assert torch.equal(s, expected), "forward is not the expected hard step"
    # Output takes ONLY the values 0.0 and 1.0 -- no soft/partial spikes.
    assert set(s.detach().unique().tolist()) <= {0.0, 1.0}, "non-binary output"
    print("PASS: output is exactly {0.0, 1.0}; threshold at v>=0 (v=0 fires).")
    print()

    # --- (2) A TRUE Heaviside would kill the gradient (the motivation) ------
    hard = (v.detach() >= 0).float()   # plain step, no surrogate
    print("--- (2) why we need a surrogate ---")
    print("d/dv of a true step is 0 everywhere except v=0 -> "
          "backprop through it gives zero gradient and nothing learns.")
    assert hard.requires_grad is False
    print("PASS: motivation confirmed.")
    print()

    # --- (3) BACKWARD is smooth, positive, non-zero around threshold --------
    # grad_output = 1 so v.grad == surrogate_grad(v).
    s.sum().backward()
    g = v.grad.clone()
    ref = surrogate_grad(v.detach())
    print("--- (3) backward = smooth surrogate ---")
    print("v          : " + " ".join(f"{x:+.2f}" for x in v.detach().tolist()))
    print("v.grad     : " + " ".join(f"{x:.4f}" for x in g.tolist()))
    assert torch.allclose(g, ref, atol=1e-7), "backward != surrogate_grad formula"
    assert torch.all(g > 0), "surrogate gradient must be strictly positive (no dead zone)"
    assert g.max().item() <= 1.0 + 1e-7, "surrogate gradient exceeds its 1.0 peak"
    print("PASS: backward matches 1/(beta|v|+1)^2, strictly positive, bounded <=1.")
    print()

    # --- (4) gradient is MAXIMAL at threshold and DECAYS away from it -------
    grid = torch.linspace(-3, 3, 601, requires_grad=True)
    spike(grid).sum().backward()
    gg = grid.grad
    peak_i = int(gg.argmax())
    print("--- (4) shape: bump centred on threshold ---")
    print(f"argmax at v = {grid[peak_i].item():+.4f}  (should be ~0)")
    print(f"grad(0.0)={surrogate_grad(torch.tensor(0.0)):.4f}  "
          f"grad(+/-0.5)={surrogate_grad(torch.tensor(0.5)):.4f}  "
          f"grad(+/-1.0)={surrogate_grad(torch.tensor(1.0)):.4f}  "
          f"grad(+/-3.0)={surrogate_grad(torch.tensor(3.0)):.4f}")
    assert abs(grid[peak_i].item()) < 1e-2, "gradient peak not at threshold"
    # Symmetric in |v|.
    assert torch.allclose(surrogate_grad(torch.tensor(0.7)),
                          surrogate_grad(torch.tensor(-0.7))), "not symmetric"
    # Monotonic decay: grad shrinks as |v| grows.
    assert (surrogate_grad(torch.tensor(0.0))
            > surrogate_grad(torch.tensor(0.5))
            > surrogate_grad(torch.tensor(1.0))
            > surrogate_grad(torch.tensor(3.0))), "not monotonically decaying"
    # ...yet still strictly non-zero far from threshold (faint but alive).
    assert surrogate_grad(torch.tensor(3.0)) > 0
    print("PASS: peak at threshold, symmetric, monotonic decay, never fully dead.")
    print()

    # --- (5) chain rule: grad scales with upstream grad_output -------------
    v2 = torch.tensor([0.3, -0.3], requires_grad=True)
    upstream = torch.tensor([2.0, 5.0])
    (spike(v2) * upstream).sum().backward()
    expect = upstream * surrogate_grad(v2.detach())
    print("--- (5) chain rule through the surrogate ---")
    print(f"upstream grad : {upstream.tolist()}")
    print(f"v2.grad       : {[round(x,5) for x in v2.grad.tolist()]}")
    print(f"expected      : {[round(x,5) for x in expect.tolist()]}")
    assert torch.allclose(v2.grad, expect, atol=1e-7), "chain rule broken"
    print("PASS: v.grad == grad_output * surrogate_grad(v).")
    print()

    # --- (6) beta sharpens/widens the bump ---------------------------------
    a = surrogate_grad(torch.tensor(0.5), beta=2.0)
    b = surrogate_grad(torch.tensor(0.5), beta=20.0)
    print("--- (6) beta controls sharpness ---")
    print(f"grad(0.5): beta=2 -> {a:.4f}   beta=20 -> {b:.4f}")
    assert a > b, "larger beta should narrow the bump (less grad at |v|=0.5)"
    print("PASS: larger beta -> narrower gradient window (hugs threshold).")
    print()

    print("ALL SURROGATE TESTS PASSED.")


if __name__ == "__main__":
    main()
