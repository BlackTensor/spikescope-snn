# SpikeScope

**Brain-inspired, event-driven anomaly detection with energy-aware computation.**

A spiking neural network (SNN), written from scratch, monitors real server
telemetry and stays computationally silent during normal operation — only
"firing" when the signal changes. It then proves, with counted operations,
that it uses far less compute than an LSTM doing the same job.

Everything runs locally on CPU. No GPU, no cloud, no paid APIs, no synthetic data.

---

## The problem

Continuous monitoring systems watch a signal that is boring almost all of the
time. A conventional model (an LSTM, say) does the same fixed amount of work on
every reading whether anything is happening or not. That is wasteful: most of
the compute is spent confirming that nothing is wrong.

A spiking neural network flips this around. Its neurons only communicate when
their input *changes* past a threshold, so on a calm signal the network is
largely silent and does almost no work. The interesting question is not just
"can an SNN detect anomalies" but **how much compute does it actually save, and
what does that cost in detection quality** — measured honestly, on real data.

## Data

- **Dataset:** [NAB (Numenta Anomaly Benchmark)](https://github.com/numenta/NAB)
  — `realAWSCloudwatch` **EC2 CPU utilization** series (`ec2_cpu_utilization_5f5533`),
  4,032 points at 5-minute sampling over ~14 days of real AWS CloudWatch telemetry.
- **Labels:** two ground-truth anomaly windows (a spiky, high-variance event and a
  sustained downward level shift), converted from NAB time-windows to per-point
  binary labels.
- **Task:** point-wise binary anomaly detection on a streaming univariate signal.
- **Imbalance (flagged, not ignored):** ~10% of points are anomalous, so raw
  accuracy is meaningless — everything is reported with precision / recall / F1 /
  PR-AUC.
- **No leakage:** the scaler is fit on the training region only; the train/test
  split is strictly chronological.

## Approach

The signal is turned into spikes and fed through a hand-written SNN. An LSTM of
near-identical size is trained on the *same* windows, split, loss and metrics as
a fair dense baseline. Then both are metered.

```mermaid
flowchart LR
    A["Raw CPU telemetry<br/>(NAB AWS CloudWatch)"] --> B["Normalize<br/>(fit on train only)"]
    B --> C["Delta encoder<br/>spike on change > threshold<br/>ON / OFF channels"]
    C --> D["LIF layer 1<br/>32 neurons"]
    D --> E["LIF layer 2<br/>16 neurons"]
    E --> F["Leaky-integrator<br/>readout"]
    F --> G["Anomaly logit<br/>per window"]

    B -.raw signal.-> H["LSTM baseline<br/>hidden 11"] -.-> G
```

**What is written from scratch (not a library black box):**

- **LIF neuron** (`src/models/lif.py`) — leaky integrate-and-fire dynamics:
  integrate input current, leak, fire when the membrane crosses threshold, reset.
- **Surrogate gradient** (`src/models/surrogate.py`) — a custom autograd
  `Function`: exact Heaviside spike in the forward pass, smooth fast-sigmoid
  (SuperSpike) derivative in the backward pass so the non-differentiable spike
  can still be trained by backprop.
- **SNN** (`src/models/snn.py`) — encoder → LIF → LIF → readout, unrolled over
  time, with per-layer spike counting for the energy analysis.
- **Delta / rate spike encoders** (`src/encoding/`) — the delta (change-based)
  encoder is the primary; it is what keeps the network silent on a calm signal.

Libraries are used only for plumbing (data loading, plotting, the web UI).

## Results

All numbers below are read from [`models/metrics.json`](models/metrics.json),
which is regenerated from the trained checkpoints — nothing here is hand-typed
or fabricated.

### Detection quality (held-out W2 anomaly)

Test stream: 110 windows, 19 anomalous (17.3% base rate), never seen in training
or model selection. Thresholds shown at two operating points: `default` (0.5)
and `tuned` (max-F1 chosen on the training set only, then frozen).

| Model | Params | PR-AUC (x base rate) | Precision (tuned) | Recall (tuned) | F1 (tuned) |
|---|---|---|---|---|---|
| **SNN** | 641 | **0.494** (x2.9) | **0.667** | 0.105 | **0.182** |
| LSTM | 628 | 0.222 (x1.3) | 0.000 | 0.000 | 0.000 |

At near-identical parameter budgets, the SNN is the **only** model that flags any
true W2 window at either threshold; the LSTM detects nothing on the held-out
anomaly.

**Why the SNN generalizes and the LSTM does not (the real story):** the LSTM
actually scored *higher* on the training anomaly (fit-F1 0.71 vs the SNN's 0.32),
but the two anomalies are different shapes — the training one is a spiky
high-variance burst near the baseline; the held-out one is a sustained downward
*level shift*. The dense LSTM reads the raw level, overfit the training shape,
and rates the low flat held-out values as "very normal." The SNN's delta encoder
responds to **change, not absolute level**, so it fires at the onset of a
level-shift it never saw in training.

**Honesty caveats (not oversold):** the SNN's absolute recall is still weak
(0.105) — it catches the anomaly *onset* but misses the flat plateau interior,
the known trade-off of a change-based encoder. And this rests on a single
held-out anomaly event, so it is an illustrative generalization contrast, not a
statistically robust benchmark.

### Energy headline (the point of the project)

Compute is counted directly: the SNN op is an event-driven **accumulate**
(one addition per spike per synapse); the LSTM op is a dense
**multiply-accumulate** paid on every timestep regardless of activity. Per-op
energy costs are taken from Horowitz (ISSCC 2014, 45 nm, 32-bit float:
add = 0.9 pJ, MAC = 4.6 pJ).

| Basis | Operations (LSTM / SNN) | Energy proxy (LSTM / SNN) |
|---|---|---|
| **Synaptic-op** (standard method) | **~7.0x** fewer ops | **~36x** less energy (0.18 vs 6.42 uJ) |
| **Count-everything** (all arithmetic) | ~2.6x fewer ops | ~11x less energy |

On the held-out stream the trained SNN keeps **72.8% of its spike slots silent**.

> **This is an estimate, and it is labeled as one.** It counts *arithmetic only*
> and ignores memory movement / dataflow, which typically dominate real
> system energy (Horowitz's own central point). Two bases are reported and both
> matter — the honest range is **~11x to ~36x** depending on what you count. The
> "72.8% silent" figure is a sparsity statistic, **not** a compute-savings number:
> the silent encoder is only ~1.6% of the SNN's operations; the compute lives in
> the dense middle projection. See [`models/metrics.json`](models/metrics.json)
> for the full breakdown, caveats and provenance.

### Figures

Raw telemetry with both labeled anomaly windows and the train/test split:

![Raw telemetry with anomalies](assets/plot_raw_telemetry.png)

SNN vs LSTM energy and operation counts (both accounting bases):

![Energy comparison](assets/plot_energy_comparison.png)

Per-window prediction timeline — the SNN fires at the anomaly onset:

![Prediction timeline](assets/plot_predictions_timeline.png)

## The app

A two-page Streamlit app (dark-technical, no emojis) runs the whole story locally
on CPU:

- **Home / Live Demo** — plain-language explainer plus a live demo that runs the
  real trained SNN over the held-out stream: telemetry streams in, the spike
  raster fires, and timestamped anomaly alerts appear when the model fires.
- **Results & Visualizations** — the detection table, the energy comparison, the
  sparsity breakdown with its caveats, and a visualization gallery — every number
  read live from `models/metrics.json`.

## How to run

Requires Python 3.14, CPU-only, everything free.

```bash
# 1. Environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
# source .venv/bin/activate
pip install -r requirements.txt
# On Linux, install the CPU-only torch build instead:
#   pip install torch==2.12.1 --index-url https://download.pytorch.org/whl/cpu

# 2. Download the NAB data
python -m src.data.download

# 3. Train both models (CPU; ~40s SNN, ~10s LSTM)
python -m src.train.train_snn
python -m src.train.train_lstm

# 4. Evaluate on the held-out stream and rebuild metrics.json
python -m src.analysis.evaluate --model snn
python -m src.analysis.evaluate --model lstm
python -m src.analysis.metrics

# 5. Launch the app
streamlit run app/app.py
```

## Repository layout

```
src/
  data/       download, window -> point labels, normalization, loaders
  encoding/   delta (primary) and rate spike encoders
  models/     LIF neuron, surrogate gradient, SNN, LSTM baseline  (from scratch)
  train/      training loops, imbalance-aware loss, metrics
  analysis/   energy / op counting, evaluation, consolidated metrics.json
  viz/        the plotting library
app/          two-page Streamlit app (Home/Live Demo + Results)
models/       saved weights + metrics.json (the single source of truth)
assets/       figures and screenshots
```

## Principles this project holds to

- **No synthetic data** — real NAB only.
- **No black-box SNN** — the LIF neuron and surrogate gradient are hand-written.
- **No faked metrics** — every number traces to a real run in `models/metrics.json`.
- **No accuracy-only claims** — imbalanced data, so precision / recall / F1 / PR-AUC.
- **No leakage** — scaler fit on train only; strictly chronological split.
- **CPU and free only.**

---

Built by Shayan Ansari · 2026.
