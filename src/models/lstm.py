"""LSTM baseline classifier -- the dense counterpart to the SNN.

This is the fair comparison partner for Phase 6. It solves the *identical* task
on the *identical* windows/labels as ``SpikeSNN``: a normalized telemetry window
``(B, T=24)`` in, a single per-window anomaly logit ``(B,)`` out (pass it through
BCEWithLogits, exactly like the SNN). Same data, same split, same loss, same
metrics -- the only thing that changes is the model, so the 6.4 detection-quality
table and the Phase 7 energy comparison are apples-to-apples.

--------------------------------------------------------------------------------
Architecture
--------------------------------------------------------------------------------
    window x        (B, T)              normalized CPU signal, T=24
      |  reshape -> (B, T, 1)           univariate continuous input
      v  LSTM(input=1, hidden=H)        dense recurrent, batch_first
    h_n             (1, B, H)           final hidden state summarizing the window
      |  fc : Linear(H -> 1)            (learnable)
      v
    logit           (B,)               anomaly score for the window

**Why continuous input, not spikes.** The SNN's whole thesis is event-driven
sparse computation on a *spike* stream. The LSTM is the standard dense baseline:
it reads the raw normalized signal directly (one real number per timestep) and
does full dense MAC work every step. Feeding it spikes would neither be the
conventional baseline nor a fair foil for the "dense vs event-driven" energy
story -- the whole point is that the LSTM pays continuously while the SNN stays
quiet. So the LSTM consumes the same normalized windows the scaler produced,
just un-encoded.

--------------------------------------------------------------------------------
Fair-comparison sizing (the point of Phase 6 is comparable models, not "biggest
model wins")
--------------------------------------------------------------------------------
The SNN has **641** learnable parameters (fc1 2->32, fc2 32->16, fc_out 16->1).
A single-layer PyTorch LSTM with input_size=1 costs ``4*H*(1) + 4*H*H + 8*H``
= ``4H^2 + 12H`` params, and the ``Linear(H->1)`` readout adds ``H + 1``.

    H = 11 -> LSTM 616 + readout 12 = 628 params   (within ~2% of 641)  <- chosen
    H = 12 -> LSTM 720 + readout 13 = 733 params   (~14% over)

``HIDDEN_SIZE = 11`` lands the LSTM at **628** parameters -- as close to the SNN's
641 as the discrete hidden-size grid allows without going over. Deliberately not
rounded up to a "nicer" 16/32: an oversized baseline would make any SNN energy
win look unfair. Both models therefore sit in the same ~640-parameter budget, so
6.4 measures architecture, not capacity.

    python -m src.models.lstm        # forward pass on real batches, shape checks
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

# Chosen to match the SNN's 641-parameter budget (see module docstring): a
# single-layer LSTM(input=1, hidden=11) + Linear(11->1) totals 628 params.
HIDDEN_SIZE = 11
NUM_LAYERS = 1


class LSTMBaseline(nn.Module):
    """Small LSTM anomaly classifier over normalized windows.

    Consumes the continuous normalized window ``(B, T)`` (reshaped to
    ``(B, T, 1)``), runs a single-layer LSTM, and reads the final hidden state
    through a linear head to a per-window logit ``(B,)``. Sized to the SNN's
    parameter budget for a fair comparison (Phase 6).
    """

    def __init__(
        self,
        hidden_size: int = HIDDEN_SIZE,
        num_layers: int = NUM_LAYERS,
    ) -> None:
        super().__init__()
        self.input_size = 1          # univariate signal, one real value per step
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=self.input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        # Linear readout on the final hidden state -> single anomaly logit.
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map a batch of normalized windows (B, T) to logits (B,).

        The window is read as a continuous univariate sequence. We classify from
        the LSTM's *final* hidden state, which summarizes the whole window after
        it has seen every point -- the natural readout for a per-window label.
        """
        if x.dim() != 2:
            raise ValueError(f"expected windows (B, T), got shape {tuple(x.shape)}")
        seq = x.unsqueeze(-1)                       # (B, T, 1)
        # h_n: (num_layers, B, H); take the top layer's final hidden state.
        _, (h_n, _c_n) = self.lstm(seq)
        last_hidden = h_n[-1]                       # (B, H)
        logits = self.fc(last_hidden).squeeze(-1)   # (B,)
        return logits

    def extra_repr(self) -> str:
        return (f"input_size={self.input_size}, hidden_size={self.hidden_size}, "
                f"num_layers={self.num_layers}")


def count_parameters(model: nn.Module) -> int:
    """Total learnable parameters (the fair-comparison number vs the SNN's 641)."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ----------------------------------------------------------------------------
# Forward-pass + shape verification (run: python -m src.models.lstm)
# ----------------------------------------------------------------------------
def main() -> None:
    torch.manual_seed(42)
    np.random.seed(42)

    from src.data.dataset import build_windowed_dataset, make_dataloaders

    train_ws, test_ws, _scaler, meta = build_windowed_dataset()
    train_loader, test_loader = make_dataloaders(train_ws, test_ws)
    T = meta["win_len"]

    model = LSTMBaseline()
    n_params = count_parameters(model)
    print("=== 6.1 LSTM baseline: (B,T) -> LSTM -> linear -> logit ===")
    print(f"model            : {model.extra_repr()}")
    print(f"learnable params : {n_params}  (LSTM + Linear head)")
    print(f"window length T  : {T}")
    print()

    # --- Fair-comparison param budget vs the SNN ---------------------------
    from src.models.snn import SpikeSNN
    snn_params = sum(p.numel() for p in SpikeSNN().parameters())
    print("--- fair-comparison sizing ---")
    print(f"SNN params       : {snn_params}")
    print(f"LSTM params      : {n_params}")
    print(f"ratio LSTM/SNN   : {n_params / snn_params:.3f}  "
          f"(within ~2% -> same capacity budget)")
    # Per-tensor breakdown so the count is auditable.
    for name, p in model.named_parameters():
        print(f"    {name:20s} {tuple(p.shape)}  = {p.numel()}")
    # Confirm the arithmetic in the docstring: 4H^2 + 12H (LSTM) + H+1 (head).
    H = model.hidden_size
    expected = (4 * H * H + 12 * H) + (H + 1)
    assert n_params == expected, f"param count {n_params} != formula {expected}"
    assert abs(n_params - snn_params) / snn_params < 0.05, \
        "LSTM should be within 5% of the SNN's parameter budget"
    print(f"param formula    : 4H^2+12H + H+1 with H={H} -> {expected}  (PASS)")
    print()

    # --- One real training batch through the network ----------------------
    xb, yb = next(iter(train_loader))
    print(f"input batch x    : {tuple(xb.shape)}  (B, T), dtype {xb.dtype}")
    logits = model(xb)
    print("--- forward pass output shapes ---")
    print(f"logits           : {tuple(logits.shape)}  (B,), dtype {logits.dtype}")

    B = xb.shape[0]
    assert logits.shape == (B,), "readout must yield one logit per window"
    assert torch.all(torch.isfinite(logits)), "non-finite logits"
    print(f"logit range      : [{logits.min():.4f}, {logits.max():.4f}]")
    print("PASS: shape correct (one logit per window), logits finite.")
    print()

    # --- Gradient flows to every learnable parameter ----------------------
    loss = nn.functional.binary_cross_entropy_with_logits(logits, yb)
    loss.backward()
    grads = {n: (p.grad is not None and torch.any(p.grad != 0).item())
             for n, p in model.named_parameters()}
    print("--- gradient reaches every learnable parameter ---")
    for n, ok in grads.items():
        print(f"  {n:20s} grad flowing: {ok}")
    assert all(grads.values()), "some learnable weights received no gradient"
    print(f"loss (untrained) : {loss.item():.4f}  (~ln2={np.log(2):.4f} expected)")
    print()

    # --- Whole loaders run without error (all batch sizes) ----------------
    n_train = sum(model(x).shape[0] for x, _ in train_loader)
    n_test = sum(model(x).shape[0] for x, _ in test_loader)
    print(f"forward over all batches: train {n_train} windows, test {n_test} windows")
    assert n_train == meta["n_train_windows"] and n_test == meta["n_test_windows"]
    print("PASS: full train/test loaders forward cleanly.")
    print()
    print("ALL LSTM FORWARD-PASS TESTS PASSED.")


if __name__ == "__main__":
    main()
