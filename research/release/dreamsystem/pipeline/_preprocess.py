# Vendored unchanged from src/sparsedream/signal/preprocess.py (research repository) by scripts/build_release_pipeline.py - do not edit here.
"""Deterministic EEG preprocessing (spec section 14).

Order of operations for the primary benchmark:

1. line-noise notch (zero-phase IIR) at the dataset's mains frequency,
   applied at the native rate when Nyquist permits;
2. polyphase anti-aliased resampling to the canonical 100 Hz;
3. zero-phase band-pass 0.5-45 Hz (4th-order Butterworth, sosfiltfilt);
4. conversion to microvolts (done in the loader, where units are known);
5. per-channel robust normalization x' = (x - median) / (1.4826 * MAD + eps).

No re-referencing is applied blindly across heterogeneous datasets; the
source reference scheme is recorded in the registry and left untouched
(average re-reference exists only as a declared ablation flag).

Every step is a pure function of (signal, config); ``preprocessing_hash``
freezes the configuration into provenance.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Any

import numpy as np
from scipy import signal as sps

import hashlib
import json


def config_hash(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()

DEFAULT_CONFIG: dict[str, Any] = {
    "target_rate_hz": 100.0,
    "band_low_hz": 0.5,
    "band_high_hz": 45.0,
    "filter_order": 4,
    "notch_quality": 30.0,
    "notch_harmonics": 2,
    "mad_epsilon": 1e-8,
    "average_rereference_ablation": False,
}


def preprocessing_hash(config: dict[str, Any]) -> str:
    merged = {**DEFAULT_CONFIG, **config}
    return config_hash(merged)


def notch_filter(
    eeg: np.ndarray,
    rate_hz: float,
    line_freq_hz: float,
    quality: float = 30.0,
    harmonics: int = 2,
) -> np.ndarray:
    """Zero-phase notch at the mains frequency and its harmonics (when below Nyquist)."""
    out = eeg.astype(np.float64, copy=True)
    nyquist = rate_hz / 2.0
    for k in range(1, harmonics + 1):
        f0 = line_freq_hz * k
        if f0 >= nyquist * 0.98:
            break
        b, a = sps.iirnotch(w0=f0, Q=quality, fs=rate_hz)
        out = sps.filtfilt(b, a, out, axis=-1)
    return out


def resample_poly(eeg: np.ndarray, rate_hz: float, target_rate_hz: float) -> np.ndarray:
    """Polyphase anti-aliased resampling to the canonical rate."""
    if abs(rate_hz - target_rate_hz) < 1e-9:
        return eeg.astype(np.float64, copy=True)
    if rate_hz < target_rate_hz:
        raise ValueError(
            f"Native rate {rate_hz} Hz is below the target {target_rate_hz} Hz; "
            "upsampling is not permitted for the primary benchmark."
        )
    frac = Fraction(target_rate_hz / rate_hz).limit_denominator(10_000)
    return sps.resample_poly(eeg.astype(np.float64), frac.numerator, frac.denominator, axis=-1)


def bandpass(
    eeg: np.ndarray,
    rate_hz: float,
    low_hz: float,
    high_hz: float,
    order: int = 4,
) -> np.ndarray:
    """Zero-phase Butterworth band-pass (offline benchmarking; spec 14.2)."""
    nyquist = rate_hz / 2.0
    high = min(high_hz, nyquist * 0.99)
    sos = sps.butter(order, [low_hz, high], btype="bandpass", fs=rate_hz, output="sos")
    return sps.sosfiltfilt(sos, eeg, axis=-1)


def robust_scale(eeg: np.ndarray, epsilon: float = 1e-8) -> np.ndarray:
    """Per-channel robust normalization using the sample's own statistics (spec 14.4)."""
    median = np.median(eeg, axis=-1, keepdims=True)
    mad = np.median(np.abs(eeg - median), axis=-1, keepdims=True)
    return (eeg - median) / (1.4826 * mad + epsilon)


def preprocess(
    eeg_uv: np.ndarray,
    native_rate_hz: float,
    line_freq_hz: float | None,
    config: dict[str, Any] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Full deterministic pipeline. Input is [channels, samples] in microvolts.

    Returns (processed float32 [channels, samples'] at the target rate,
    provenance dict including the preprocessing hash).
    """
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    if eeg_uv.ndim != 2:
        raise ValueError("EEG must be [channels, samples].")
    if not np.isfinite(native_rate_hz) or native_rate_hz <= 0:
        raise ValueError(f"Invalid native sampling rate {native_rate_hz}.")

    x = eeg_uv.astype(np.float64, copy=True)
    # NaNs (missing samples) are interpolated for filtering stability only;
    # their locations remain flagged in the artifact mask computed on the
    # raw signal, so masked-out data never silently re-enters analysis.
    nan_mask = ~np.isfinite(x)
    if nan_mask.any():
        for c in range(x.shape[0]):
            bad = nan_mask[c]
            if bad.all():
                x[c] = 0.0
            elif bad.any():
                idx = np.arange(x.shape[1])
                x[c, bad] = np.interp(idx[bad], idx[~bad], x[c, ~bad])

    if line_freq_hz is not None:
        x = notch_filter(
            x,
            native_rate_hz,
            line_freq_hz,
            quality=cfg["notch_quality"],
            harmonics=cfg["notch_harmonics"],
        )
    x = resample_poly(x, native_rate_hz, cfg["target_rate_hz"])
    x = bandpass(
        x,
        cfg["target_rate_hz"],
        cfg["band_low_hz"],
        cfg["band_high_hz"],
        order=cfg["filter_order"],
    )
    # Per-channel scale of the robust normalization (absolute amplitude = normalized x scale); kept because
    # absolute low-frequency power is where the within-person dreaming marker lives (2026-10-12 audit).
    median = np.median(x, axis=-1, keepdims=True)
    channel_scale = (1.4826 * np.median(np.abs(x - median), axis=-1) + cfg["mad_epsilon"]).astype(np.float32)
    x = robust_scale(x, epsilon=cfg["mad_epsilon"])

    provenance = {
        "channel_scale": channel_scale,
        "preprocessing_hash": preprocessing_hash(cfg),
        "config": cfg,
        "native_rate_hz": float(native_rate_hz),
        "line_freq_hz": None if line_freq_hz is None else float(line_freq_hz),
    }
    return x.astype(np.float32), provenance


def resample_mask(mask: np.ndarray, native_rate_hz: float, target_rate_hz: float) -> np.ndarray:
    """Carry a boolean per-sample mask through resampling (any overlap -> flagged)."""
    if abs(native_rate_hz - target_rate_hz) < 1e-9:
        return mask.copy()
    c, t = mask.shape
    t_new = int(round(t * target_rate_hz / native_rate_hz))
    src_idx = np.minimum((np.arange(t_new) * native_rate_hz / target_rate_hz).astype(int), t - 1)
    ratio = max(int(np.ceil(native_rate_hz / target_rate_hz)), 1)
    out = np.zeros((c, t_new), dtype=bool)
    for k in range(ratio):
        idx = np.minimum(src_idx + k, t - 1)
        out |= mask[:, idx]
    return out
