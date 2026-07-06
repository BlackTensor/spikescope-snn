"""Windowing, normalization, chronological split, PyTorch loaders.

This module builds the model-ready dataset from the raw NAB CPU series. It is
filled in across Phase 2, one task at a time:

    2.1  normalization      <-- implemented here
    2.2  windowing          <-- implemented here
    2.3  chronological split <-- implemented here
    2.4  Dataset / DataLoader <-- implemented here
    2.5  sanity plot

Normalization + split are coupled by the no-leakage rule: the scaler may only
see training points. We therefore fix the split boundary now and fit the scaler
strictly on the train region.

Split decision (approved): chronological boundary at index ``SPLIT_IDX = 2700``.
    train = idx 0..2699   (2700 pts, ~67%)  -> contains anomaly window W1
    test  = idx 2700..4031 (1332 pts, ~33%) -> contains anomaly window W2
Both regions hold one full anomaly window, so the test stream has positives to
evaluate on. See the Phase 2 proposal in the progress log for the full rationale.

    python -m src.data.dataset       # prints a normalization + leakage summary
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from src.data.labels import PRIMARY_SERIES, class_balance, point_labels_for_series

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = REPO_ROOT / "data" / "raw"

# --- Chronological split boundary (approved; see module docstring) -----------
# Test region begins at this index. W1 (1171-1371) stays in train; W2
# (2830-3030) falls fully in test, with ~130 normal points of lead-in before it.
SPLIT_IDX = 2700

# --- Windowing scheme (2.2) --------------------------------------------------
# WINDOW_LEN = 24 points (~2 h at 5-min sampling); STRIDE = 12 = 50% overlap.
#
# Why 24/12: the two anomalies are 201-pt regions, far longer than one window,
# so a single window never spans a whole anomaly. That is fine -- the detection
# signal is the *onset* (a sharp level shift), which unfolds over a few points;
# a 24-pt window straddling that onset captures "a shift beginning" clearly.
# Shorter would starve context; much longer (48/64) would blur the onset AND
# halve the number of training examples in an already-small series (4032 pts,
# only 2 anomalies). Stride 12 yields ~335 windows overall -- enough examples
# without diluting the rare positive class.
#
# Label rule: "any-anomalous-point-in-window" -- a window is positive (1) iff it
# contains >=1 anomalous point. Chosen over majority vote because the task is
# early detection: majority vote only fires once a window is >50% inside an
# anomaly, discarding the onset windows we most want, and under ~10% imbalance
# it would nearly zero out the positive class. Trade-off: windows overlapping an
# anomaly edge are labeled positive despite being mostly normal -> mild label
# noise at boundaries, which is acceptable and consistent with onset detection.
#
# Seam rule (from 2.1): no window may span the train/test boundary at SPLIT_IDX.
# We enforce this by windowing the train region [0, SPLIT_IDX) and the test
# region [SPLIT_IDX, N) *independently*, so a straddling window is never emitted
# (i.e. dropped, not clipped). build_windowed_dataset() reports how many global
# windows this drops, as an explicit check.
WINDOW_LEN = 24
STRIDE = 12

# --- Loaders (2.4) -----------------------------------------------------------
# Train loader shuffles batches (order within an epoch is irrelevant to the
# model and helps optimization); the chronological split itself is untouched, so
# this does NOT leak. Test loader stays unshuffled to preserve stream order for
# evaluation and prediction-timeline plots.
BATCH_SIZE = 32
SEED = 42


@dataclass(frozen=True)
class WindowSet:
    """A set of fixed-length windows carved from one contiguous region.

    X        : (n_windows, WINDOW_LEN) float32 -- normalized signal per window.
    y        : (n_windows,) int8               -- per-window label ("any" rule).
    y_point  : (n_windows, WINDOW_LEN) int8    -- per-point labels within each
               window, retained so a point-wise readout stays possible later
               without re-windowing. The per-window label ``y`` is the primary
               supervision target.
    starts   : (n_windows,) int32              -- absolute start index of each
               window in the original 4032-pt series.
    """

    X: np.ndarray
    y: np.ndarray
    y_point: np.ndarray
    starts: np.ndarray

    def __len__(self) -> int:
        return int(self.X.shape[0])


def window_starts(region_start: int, region_end: int,
                  win_len: int = WINDOW_LEN, stride: int = STRIDE) -> np.ndarray:
    """Absolute start indices for windows fully inside [region_start, region_end).

    Only windows whose full span ``[s, s + win_len)`` lies within the region are
    emitted; a trailing partial window is not padded (kept simple, no leakage of
    the seam). Returns an int array (possibly empty if the region is too short).
    """
    last_start = region_end - win_len  # inclusive; s+win_len <= region_end
    if last_start < region_start:
        return np.empty(0, dtype=np.int64)
    return np.arange(region_start, last_start + 1, stride, dtype=np.int64)


def make_windows(
    values: np.ndarray,
    point_labels: np.ndarray,
    region_start: int,
    region_end: int,
    win_len: int = WINDOW_LEN,
    stride: int = STRIDE,
) -> WindowSet:
    """Carve windows from ``values`` over [region_start, region_end).

    ``values`` is the normalized full series; ``point_labels`` the aligned
    per-point binary labels. Window label uses the "any-anomalous" rule.
    """
    starts = window_starts(region_start, region_end, win_len, stride)
    # Gather rows via broadcast indexing: (n_windows, win_len).
    idx = starts[:, None] + np.arange(win_len)[None, :]
    X = values[idx].astype(np.float32)
    y_point = point_labels[idx].astype(np.int8)
    y = (y_point.any(axis=1)).astype(np.int8)  # "any-anomalous-point" rule
    return WindowSet(X=X, y=y, y_point=y_point, starts=starts.astype(np.int32))


def verify_chronological_split(
    train_ws: WindowSet,
    test_ws: WindowSet,
    split_idx: int,
    timestamps: pd.DatetimeIndex,
) -> dict:
    """Prove the train/test split respects the stream (2.3).

    A chronological split for a streaming signal must satisfy, with NO shuffling:
      - windows kept in time order within each set (starts strictly increasing);
      - every train point strictly precedes the split, every test point at/after;
      - train and test point-index ranges are disjoint (no window shares a point
        across the seam) -> no temporal leakage;
      - the latest train timestamp precedes the earliest test timestamp.

    Returns a dict of named boolean checks and the boundary indices/times.
    Raises AssertionError if any check fails (a broken split must be loud).
    """
    # Absolute point indices each set touches.
    tr_pts_min = int(train_ws.starts.min())
    tr_pts_max = int((train_ws.starts + WINDOW_LEN - 1).max())
    te_pts_min = int(test_ws.starts.min())
    te_pts_max = int((test_ws.starts + WINDOW_LEN - 1).max())

    checks = {
        "train_starts_increasing": bool(np.all(np.diff(train_ws.starts) > 0)),
        "test_starts_increasing": bool(np.all(np.diff(test_ws.starts) > 0)),
        "train_all_before_split": tr_pts_max < split_idx,
        "test_all_at_or_after_split": te_pts_min >= split_idx,
        "index_ranges_disjoint": tr_pts_max < te_pts_min,
        "train_time_before_test_time": timestamps[tr_pts_max] < timestamps[te_pts_min],
    }
    if not all(checks.values()):
        failed = [k for k, v in checks.items() if not v]
        raise AssertionError(f"chronological split violated: {failed}")

    checks["_train_point_range"] = (tr_pts_min, tr_pts_max)
    checks["_test_point_range"] = (te_pts_min, te_pts_max)
    checks["_train_last_time"] = timestamps[tr_pts_max]
    checks["_test_first_time"] = timestamps[te_pts_min]
    return checks


def build_windowed_dataset(
    series_filename: str = PRIMARY_SERIES,
    split_idx: int = SPLIT_IDX,
    win_len: int = WINDOW_LEN,
    stride: int = STRIDE,
    method: str = "standard",
    raw_dir: Path = RAW_DIR,
) -> tuple[WindowSet, WindowSet, "Scaler", dict]:
    """Normalize, then window the train and test regions independently.

    Returns (train_windows, test_windows, scaler, meta). Windowing each region
    separately guarantees no window straddles the seam at ``split_idx``. ``meta``
    records the straddle-drop count (global windows minus train+test) as a check.
    """
    ts, _, norm, scaler = normalize_series(series_filename, split_idx, method, raw_dir)
    _, y_point = point_labels_for_series(series_filename, raw_dir)
    n = norm.shape[0]

    train_ws = make_windows(norm, y_point, 0, split_idx, win_len, stride)
    test_ws = make_windows(norm, y_point, split_idx, n, win_len, stride)

    # Explicit seam check: how many windows would a single global pass emit, and
    # how many did region-separate windowing drop? A straddling window has
    # start in [split_idx - win_len + 1, split_idx - 1].
    n_global = len(window_starts(0, n, win_len, stride))
    n_dropped = n_global - (len(train_ws) + len(test_ws))
    meta = {
        "n_points": n,
        "split_idx": split_idx,
        "win_len": win_len,
        "stride": stride,
        "n_train_windows": len(train_ws),
        "n_test_windows": len(test_ws),
        "n_global_windows": n_global,
        "n_straddle_dropped": n_dropped,
        "timestamps": ts,
    }
    return train_ws, test_ws, scaler, meta


def load_series_values(
    series_filename: str = PRIMARY_SERIES,
    raw_dir: Path = RAW_DIR,
) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """Load the raw series as (timestamps, float64 values), 1:1 aligned."""
    df = pd.read_csv(Path(raw_dir) / series_filename, parse_dates=["timestamp"])
    ts = pd.DatetimeIndex(df["timestamp"])
    values = df["value"].to_numpy(dtype=np.float64)
    return ts, values


@dataclass(frozen=True)
class Scaler:
    """A 1-D normalizer whose parameters are fit on the train region only.

    Kept deliberately explicit (rather than an sklearn object) so the leakage
    boundary is inspectable: ``fit_end`` records exactly how many leading points
    the parameters were estimated from, and nothing else can have influenced
    them.

    method:
        "standard" - z-score: (x - mean) / std   (default)
        "minmax"   - (x - min) / (max - min)

    We default to z-score. The train region contains anomaly window W1 (a level
    shift plus spikes); min-max would let that anomaly's extreme values set the
    whole scale, whereas mean/std is less distorted by it. z-score also centers
    the signal near zero, which suits the delta / LIF encoding downstream.
    """

    method: str
    center: float  # mean (standard) or min (minmax)
    scale: float   # std  (standard) or (max - min) (minmax)
    fit_end: int   # number of leading points the fit used (exclusive end)

    @classmethod
    def fit(
        cls,
        values: np.ndarray,
        fit_end: int = SPLIT_IDX,
        method: str = "standard",
    ) -> "Scaler":
        """Estimate normalization params from ``values[:fit_end]`` only."""
        train = np.asarray(values, dtype=np.float64)[:fit_end]
        if train.size == 0:
            raise ValueError("fit_end must leave at least one training point")
        if method == "standard":
            center = float(train.mean())
            scale = float(train.std())
        elif method == "minmax":
            center = float(train.min())
            scale = float(train.max() - train.min())
        else:
            raise ValueError(f"unknown method {method!r} (use 'standard'|'minmax')")
        if scale == 0.0:
            # Degenerate constant train region; avoid divide-by-zero.
            scale = 1.0
        return cls(method=method, center=center, scale=scale, fit_end=int(fit_end))

    def transform(self, values: np.ndarray) -> np.ndarray:
        """Apply the fitted transform to an arbitrary slice of the series."""
        x = np.asarray(values, dtype=np.float64)
        return (x - self.center) / self.scale


def normalize_series(
    series_filename: str = PRIMARY_SERIES,
    split_idx: int = SPLIT_IDX,
    method: str = "standard",
    raw_dir: Path = RAW_DIR,
) -> tuple[pd.DatetimeIndex, np.ndarray, np.ndarray, Scaler]:
    """Load, fit scaler on train only, and normalize the full series.

    Returns (timestamps, raw_values, normalized_values, scaler). The scaler is
    fit on ``values[:split_idx]`` and applied to all points, so no test-region
    statistics leak into the normalization.
    """
    ts, values = load_series_values(series_filename, raw_dir)
    scaler = Scaler.fit(values, fit_end=split_idx, method=method)
    normalized = scaler.transform(values)
    return ts, values, normalized, scaler


class WindowDataset(Dataset):
    """PyTorch Dataset over a WindowSet.

    Yields ``(x, y)`` where:
        x : float32 tensor (WINDOW_LEN,)  -- normalized signal window.
        y : float32 scalar tensor         -- per-window label (for BCE-style loss).

    The per-point labels and start index are kept as attributes (``y_point``,
    ``starts``) for later point-wise readout / plotting, but are not returned per
    item to keep batches simple.
    """

    def __init__(self, ws: WindowSet):
        self.X = torch.from_numpy(np.ascontiguousarray(ws.X))          # float32
        self.y = torch.from_numpy(ws.y.astype(np.float32))             # float32
        self.y_point = torch.from_numpy(ws.y_point.astype(np.float32))
        self.starts = torch.from_numpy(ws.starts.astype(np.int64))

    def __len__(self) -> int:
        return int(self.X.shape[0])

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.X[i], self.y[i]


def make_dataloaders(
    train_ws: WindowSet,
    test_ws: WindowSet,
    batch_size: int = BATCH_SIZE,
    seed: int = SEED,
) -> tuple[DataLoader, DataLoader]:
    """Build train (shuffled) and test (unshuffled) DataLoaders.

    Shuffling the train loader reorders batches within an epoch only; the
    chronological split is fixed upstream, so no temporal leakage is introduced.
    The test loader keeps stream order for evaluation. A seeded generator makes
    the train shuffle reproducible.
    """
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        WindowDataset(train_ws), batch_size=batch_size, shuffle=True,
        generator=generator, drop_last=False,
    )
    test_loader = DataLoader(
        WindowDataset(test_ws), batch_size=batch_size, shuffle=False,
        drop_last=False,
    )
    return train_loader, test_loader


def _describe(x: np.ndarray) -> str:
    return (f"mean={x.mean():+.4f} std={x.std():.4f} "
            f"min={x.min():+.4f} max={x.max():+.4f}")


def main() -> None:
    ts, raw, norm, scaler = normalize_series()
    _, y = point_labels_for_series()

    n = len(raw)
    tr = slice(0, SPLIT_IDX)
    te = slice(SPLIT_IDX, n)

    print("=== 2.1 Normalization:", PRIMARY_SERIES, "===")
    print(f"points            : {n}")
    print(f"split boundary    : idx {SPLIT_IDX}  ({ts[SPLIT_IDX]})")
    print(f"  train           : idx 0..{SPLIT_IDX - 1}  ({SPLIT_IDX} pts, "
          f"{100 * SPLIT_IDX / n:.1f}%)")
    print(f"  test            : idx {SPLIT_IDX}..{n - 1}  ({n - SPLIT_IDX} pts, "
          f"{100 * (n - SPLIT_IDX) / n:.1f}%)")
    print()
    print(f"scaler method     : {scaler.method}")
    print(f"scaler fit_end    : {scaler.fit_end}  (leading pts used for fit)")
    print(f"scaler center     : {scaler.center:.6f}")
    print(f"scaler scale      : {scaler.scale:.6f}")
    print()
    print("raw  train :", _describe(raw[tr]))
    print("raw  test  :", _describe(raw[te]))
    print("norm train :", _describe(norm[tr]))
    print("norm test  :", _describe(norm[te]))
    print()

    # Leakage check: normalized TRAIN must have ~0 mean / ~1 std by construction
    # (z-score fit on exactly this slice). TEST is expected to drift from that,
    # which is correct -- its stats were NOT used to set the scale.
    if scaler.method == "standard":
        ok = abs(norm[tr].mean()) < 1e-9 and abs(norm[tr].std() - 1.0) < 1e-9
        print(f"leakage check     : train mean~0 & std~1 -> {ok}  "
              f"(test stats intentionally NOT forced to 0/1)")

    # Confirm both regions still carry positives after the split.
    print()
    cb_tr, cb_te = class_balance(y[tr]), class_balance(y[te])
    print(f"train positives   : {cb_tr['n_pos']} / {cb_tr['n']} "
          f"({cb_tr['pos_pct']:.2f}%)  <- W1")
    print(f"test  positives   : {cb_te['n_pos']} / {cb_te['n']} "
          f"({cb_te['pos_pct']:.2f}%)  <- W2")

    # --- 2.2 Windowing ------------------------------------------------------
    train_ws, test_ws, _, meta = build_windowed_dataset()
    print()
    print("=== 2.2 Windowing (len={win_len}, stride={stride}, "
          "rule='any-anomalous') ===".format(**meta))
    print(f"train windows     : {meta['n_train_windows']}  shape X="
          f"{train_ws.X.shape} y={train_ws.y.shape}")
    print(f"test  windows     : {meta['n_test_windows']}  shape X="
          f"{test_ws.X.shape} y={test_ws.y.shape}")
    print(f"global windows    : {meta['n_global_windows']}  "
          f"(single pass, ignoring seam)")
    print(f"straddle dropped  : {meta['n_straddle_dropped']}  "
          f"(= global - train - test; windows spanning idx {SPLIT_IDX})")

    # Seam check: no train window may reach >= SPLIT_IDX; no test window < it.
    tr_max_end = int((train_ws.starts + WINDOW_LEN).max())
    te_min_start = int(test_ws.starts.min())
    seam_ok = tr_max_end <= SPLIT_IDX and te_min_start >= SPLIT_IDX
    print(f"seam integrity    : train last-end={tr_max_end} <= {SPLIT_IDX} and "
          f"test first-start={te_min_start} >= {SPLIT_IDX} -> {seam_ok}")

    # Positive-window counts under the "any" rule.
    print(f"train pos windows : {int(train_ws.y.sum())} / {len(train_ws)} "
          f"({100 * train_ws.y.mean():.2f}%)")
    print(f"test  pos windows : {int(test_ws.y.sum())} / {len(test_ws)} "
          f"({100 * test_ws.y.mean():.2f}%)")

    # --- 2.3 Chronological split integrity ----------------------------------
    checks = verify_chronological_split(train_ws, test_ws, SPLIT_IDX,
                                        meta["timestamps"])
    print()
    print("=== 2.3 Chronological split (no shuffle, stream-respecting) ===")
    tr_lo, tr_hi = checks["_train_point_range"]
    te_lo, te_hi = checks["_test_point_range"]
    print(f"train point range : idx {tr_lo}..{tr_hi}  "
          f"({checks['_train_last_time']} last)")
    print(f"test  point range : idx {te_lo}..{te_hi}  "
          f"({checks['_test_first_time']} first)")
    for name in ("train_starts_increasing", "test_starts_increasing",
                 "train_all_before_split", "test_all_at_or_after_split",
                 "index_ranges_disjoint", "train_time_before_test_time"):
        print(f"  [{'PASS' if checks[name] else 'FAIL'}] {name}")

    # --- 2.4 DataLoaders ----------------------------------------------------
    train_loader, test_loader = make_dataloaders(train_ws, test_ws)
    print()
    print(f"=== 2.4 DataLoaders (batch_size={BATCH_SIZE}, seed={SEED}) ===")
    print(f"train loader      : {len(train_loader.dataset)} samples, "
          f"{len(train_loader)} batches, shuffle=True")
    print(f"test  loader      : {len(test_loader.dataset)} samples, "
          f"{len(test_loader)} batches, shuffle=False")
    xb, yb = next(iter(train_loader))
    print(f"train batch shapes: X={tuple(xb.shape)} ({xb.dtype})  "
          f"y={tuple(yb.shape)} ({yb.dtype})")
    xb2, yb2 = next(iter(test_loader))
    print(f"test  batch shapes: X={tuple(xb2.shape)} ({xb2.dtype})  "
          f"y={tuple(yb2.shape)} ({yb2.dtype})")
    # Confirm test loader preserves stream order (first batch = first windows).
    first_starts = test_loader.dataset.starts[:len(yb2)]
    ordered = bool(torch.all(torch.diff(first_starts) > 0))
    print(f"test order kept   : first test batch starts strictly increasing "
          f"-> {ordered}")


if __name__ == "__main__":
    main()
