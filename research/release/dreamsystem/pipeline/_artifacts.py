# Vendored unchanged from src/sparsedream/signal/artifacts.py (research repository) by scripts/build_release_pipeline.py - do not edit here.
"""Artifact indicators, masks and per-patch quality features (spec sections 14.5, 28).

Indicators computed on the raw microvolt signal (before normalization):

* saturation / clipping (rail-riding runs of identical extreme values)
* flat signal (rolling standard deviation below threshold)
* extreme amplitude
* excessive derivative (step artifacts, electrode pops)
* line-noise contamination (narrowband power ratio at the mains frequency)
* missing samples (non-finite values)
* excessive variance (rolling variance far above the channel's median)
* electrode dropout (a channel that is flat/missing for most of the window)

Artifact intervals are masked, never deleted. The eight per-channel-patch
quality features of section 28 are deterministic functions of the raw
signal and the artifact mask.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import signal as sps

DEFAULT_CONFIG: dict[str, Any] = {
    "extreme_amplitude_uv": 300.0,
    "clip_amplitude_uv": 500.0,
    "clip_run_samples": 5,
    "flat_window_s": 1.0,
    "flat_std_uv": 0.05,
    "derivative_uv_per_sample": 80.0,
    "variance_window_s": 1.0,
    "variance_ratio": 25.0,
    "line_noise_ratio": 0.5,
    "dropout_fraction": 0.9,
    # A one-second bin counts as usable when at least this fraction of
    # present channels is at least this artifact-free within the bin.
    "usable_second_channel_fraction": 0.5,
    "usable_second_clean_fraction": 0.5,
    "min_usable_seconds_primary": 10.0,
    # False reproduces every input built before 2026-10-08. True evaluates the amplitude,
    # flatness, derivative, variance and line-noise indicators on a mains-notched copy
    # (clipping and missing samples stay on the raw signal): heavy but removable mains
    # noise otherwise marks clean channels as dropout (LODE: 42% of channel slots).
    "indicators_after_notch": False,
}


def _rolling_std(x: np.ndarray, window: int) -> np.ndarray:
    """Per-sample rolling std (same length), via cumulative sums."""
    window = max(window, 2)
    pad = window // 2
    xp = np.pad(x, ((0, 0), (pad, window - 1 - pad)), mode="edge")
    c1 = np.cumsum(np.insert(xp, 0, 0.0, axis=-1), axis=-1)
    c2 = np.cumsum(np.insert(xp**2, 0, 0.0, axis=-1), axis=-1)
    n = float(window)
    mean = (c1[:, window:] - c1[:, :-window]) / n
    mean2 = (c2[:, window:] - c2[:, :-window]) / n
    var = np.maximum(mean2 - mean**2, 0.0)
    return np.sqrt(var[:, : x.shape[1]])


def _run_lengths_mask(equal: np.ndarray, min_run: int) -> np.ndarray:
    """Mask samples belonging to runs of True of at least min_run length."""
    c, t = equal.shape
    out = np.zeros_like(equal)
    for ch in range(c):
        row = equal[ch]
        if not row.any():
            continue
        diff = np.diff(row.astype(np.int8))
        starts = list(np.where(diff == 1)[0] + 1)
        ends = list(np.where(diff == -1)[0] + 1)
        if row[0]:
            starts.insert(0, 0)
        if row[-1]:
            ends.append(t)
        for s, e in zip(starts, ends):
            if e - s >= min_run:
                out[ch, s:e] = True
    return out


def line_noise_ratio(eeg: np.ndarray, rate_hz: float, line_freq_hz: float) -> np.ndarray:
    """Per-channel narrowband (mains +/- 1 Hz) to broadband power ratio."""
    nperseg = min(eeg.shape[1], int(rate_hz * 2))
    freqs, psd = sps.welch(eeg, fs=rate_hz, nperseg=nperseg, axis=-1)
    band = (freqs >= line_freq_hz - 1.0) & (freqs <= line_freq_hz + 1.0)
    if not band.any():
        return np.zeros(eeg.shape[0])
    narrow = psd[:, band].sum(axis=-1)
    broad = psd.sum(axis=-1) + 1e-12
    return narrow / broad


def artifact_mask(
    eeg_uv: np.ndarray,
    rate_hz: float,
    line_freq_hz: float | None = None,
    config: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute (mask [channels, samples], channel_dropout [channels]).

    True in the mask marks artifact samples. Channels flagged as dropout
    are additionally masked over their full extent.
    """
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    x = eeg_uv.astype(np.float64)
    c, t = x.shape
    mask = np.zeros((c, t), dtype=bool)

    finite = np.isfinite(x)
    mask |= ~finite
    x = np.where(finite, x, 0.0)

    raw_extreme = np.abs(x) > cfg["extreme_amplitude_uv"]

    near_rail = np.abs(x) >= cfg["clip_amplitude_uv"]
    repeated = np.zeros_like(near_rail)
    repeated[:, 1:] = x[:, 1:] == x[:, :-1]
    mask |= _run_lengths_mask(near_rail | (repeated & (np.abs(x) >= cfg["extreme_amplitude_uv"])),
                              cfg["clip_run_samples"])
    if cfg["indicators_after_notch"] and line_freq_hz is not None:
        from ._preprocess import notch_filter

        x = notch_filter(x, rate_hz, line_freq_hz)
        mask |= np.abs(x) > cfg["extreme_amplitude_uv"]
    else:
        mask |= raw_extreme

    flat_window = int(cfg["flat_window_s"] * rate_hz)
    rstd = _rolling_std(x, flat_window)
    mask |= rstd < cfg["flat_std_uv"]

    deriv = np.zeros_like(x)
    deriv[:, 1:] = np.abs(np.diff(x, axis=-1))
    mask |= deriv > cfg["derivative_uv_per_sample"]

    var_window = int(cfg["variance_window_s"] * rate_hz)
    rvar = _rolling_std(x, var_window) ** 2
    med = np.median(rvar, axis=-1, keepdims=True) + 1e-12
    mask |= rvar > cfg["variance_ratio"] * med

    if line_freq_hz is not None:
        noisy = line_noise_ratio(x, rate_hz, line_freq_hz) > cfg["line_noise_ratio"]
        mask[noisy, :] = True

    dropout = mask.mean(axis=-1) >= cfg["dropout_fraction"]
    mask[dropout, :] = True
    return mask, dropout


def usable_seconds(
    mask: np.ndarray,
    channel_mask: np.ndarray,
    rate_hz: float,
    config: dict[str, Any] | None = None,
) -> float:
    """Usable seconds in a window under the section 14.5 exclusion rule."""
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    step = int(rate_hz)
    present = channel_mask.astype(bool)
    if not present.any():
        return 0.0
    n_seconds = mask.shape[1] // step
    usable = 0
    for s in range(n_seconds):
        seg = mask[present, s * step : (s + 1) * step]
        clean_fraction = 1.0 - seg.mean(axis=-1)
        good_channels = (clean_fraction >= cfg["usable_second_clean_fraction"]).mean()
        if good_channels >= cfg["usable_second_channel_fraction"]:
            usable += 1
    return float(usable)


_QUALITY_BANDS = None  # quality features are broadband; spectral bands live in the model


def quality_features(
    eeg_uv: np.ndarray,
    mask: np.ndarray,
    rate_hz: float,
    line_freq_hz: float | None,
    patch_s: float = 2.0,
    stride_s: float = 1.0,
    config: dict[str, Any] | None = None,
) -> np.ndarray:
    """Eight deterministic quality features per channel patch (spec section 28).

    Feature order:
      0 artifact fraction
      1 robust amplitude (median absolute value, log1p microvolts)
      2 robust variance (MAD-based, log1p)
      3 flatness (fraction of samples in low-derivative runs)
      4 clipping fraction
      5 derivative outlier fraction
      6 line-noise ratio
      7 missing-data fraction
    """
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    x = eeg_uv.astype(np.float64)
    c, t = x.shape
    patch = int(patch_s * rate_hz)
    stride = int(stride_s * rate_hz)
    n_patches = max((t - patch) // stride + 1, 0)
    feats = np.zeros((c, n_patches, 8), dtype=np.float32)

    finite = np.isfinite(x)
    xf = np.where(finite, x, 0.0)
    deriv = np.zeros_like(xf)
    deriv[:, 1:] = np.abs(np.diff(xf, axis=-1))
    if line_freq_hz is not None:
        ln_ratio_full = line_noise_ratio(xf, rate_hz, line_freq_hz)
    else:
        ln_ratio_full = np.zeros(c)

    for p in range(n_patches):
        sl = slice(p * stride, p * stride + patch)
        seg = xf[:, sl]
        seg_mask = mask[:, sl]
        seg_finite = finite[:, sl]
        med = np.median(np.abs(seg), axis=-1)
        mad = np.median(np.abs(seg - np.median(seg, axis=-1, keepdims=True)), axis=-1)
        feats[:, p, 0] = seg_mask.mean(axis=-1)
        feats[:, p, 1] = np.log1p(med)
        feats[:, p, 2] = np.log1p((1.4826 * mad) ** 2)
        feats[:, p, 3] = (deriv[:, sl] < cfg["flat_std_uv"]).mean(axis=-1)
        feats[:, p, 4] = (np.abs(seg) >= cfg["clip_amplitude_uv"]).mean(axis=-1)
        feats[:, p, 5] = (deriv[:, sl] > cfg["derivative_uv_per_sample"]).mean(axis=-1)
        feats[:, p, 6] = ln_ratio_full
        feats[:, p, 7] = 1.0 - seg_finite.mean(axis=-1)
    return feats
