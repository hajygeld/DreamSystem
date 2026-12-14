"""From an EDF file to the segment the decoders read. Mirrors the research ingestion step by step (DREAM package loader
and build_sample of the research repository, preprocessing v2):

EDF -> microvolts (units from the EDF header) -> listed bad channels dropped -> EEG channels with a known position ->
artefact indicators -> 50/60 Hz notch, 100 Hz, 0.5-45 Hz, per-channel robust scale -> trimmed to whole seconds ending at
the awakening -> exclusion if fewer than 10 usable seconds in the last 20 s -> arousal estimate -> up to 118 s ending two
seconds before the arousal.

The recording must END at the awakening (as DREAM packages do)."""
import shutil
import tempfile
from pathlib import Path

import numpy as np

from . import _artifacts as art
from . import _decoder
from . import _preprocess as pre
from ._arousal import arousal_seconds
from ._montage import is_eeg_channel, resolve_montage

PREPROCESSING = dict(target_rate_hz=100.0, band_low_hz=0.5, band_high_hz=45.0, filter_order=4, notch_quality=30.0, notch_harmonics=2, mad_epsilon=1.0e-8,
                     average_rereference_ablation=False)
ARTIFACTS = dict(extreme_amplitude_uv=300.0, clip_amplitude_uv=500.0, clip_run_samples=5, flat_window_s=1.0, flat_std_uv=0.05, derivative_uv_per_sample=80.0,
                 variance_window_s=1.0, variance_ratio=25.0, line_noise_ratio=0.5, dropout_fraction=0.9, usable_second_channel_fraction=0.5,
                 usable_second_clean_fraction=0.5, min_usable_seconds_primary=10.0, indicators_after_notch=True)
PRIMARY_SECONDS = 20          # the exclusion rule looks at the last 20 s before the awakening
SEGMENT_SAMPLES = 11800       # 118 s at 100 Hz
MIN_READ_SAMPLES = 3000       # recordings read by the system had at least 30 s of segment
_VOLTAGE = {"v", "mv", "uv", "µv"}
_UNLABELED = {"uv": 1.0, "µv": 1.0, "mv": 1e3, "v": 1e6}


class RecordingExcluded(ValueError):
    """The recording fails a rule the research ingestion also applied; `reason` says which."""

    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


def _physical_dims(path):
    """Channel label -> physical-dimension string, straight from the EDF header."""
    with open(path, "rb") as f:
        header = f.read(256)
        ns = int(header[252:256].decode().strip())
        labels = [f.read(16).decode("ascii", "replace").strip() for _ in range(ns)]
        f.read(ns * 80)
        dims = [f.read(8).decode("ascii", "replace").strip() for _ in range(ns)]
    return dict(zip(labels, dims))


def read_edf(path, tail_seconds=None, unlabeled_units=None):
    """-> (data in microvolts [channels, samples], channel names, sampling rate).

    Channels whose EDF physical dimension is a voltage are converted to microvolts; channels with another dimension are
    kept unscaled (they are dropped later, having no electrode position); channels with NO dimension are refused unless
    `unlabeled_units` ('uV', 'mV' or 'V') says what they are. A header with an invalid start date or time (some packages)
    is read from a temporary copy with those fields neutralised; signal bytes are untouched.
    tail_seconds: keep only the final part of the recording (it must still end at the awakening)."""
    import mne
    path = Path(path)

    def open_(source):
        raw = mne.io.read_raw_edf(source, preload=tail_seconds is None, verbose="error")
        if tail_seconds is not None:
            keep = round(float(tail_seconds) * raw.info["sfreq"])
            if raw.n_times > keep:
                raw.crop(tmin=raw.times[raw.n_times - keep], tmax=None, include_tmax=True)
            raw.load_data()
        return raw
    try:
        raw = open_(path)
    except ValueError:
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp) / path.name
            shutil.copy2(path, copy)
            with open(copy, "r+b") as f:
                f.seek(168)
                f.write(b"01.01.85")
                f.seek(176)
                f.write(b"00.00.00")
            raw = open_(copy)
    dims = _physical_dims(path)
    factors, unlabeled = np.empty(len(raw.ch_names)), []
    for i, name in enumerate(raw.ch_names):
        dim = dims.get(name, "").lower()
        if dim in _VOLTAGE:
            factors[i] = 1e6  # MNE returns volts
        elif dim == "":
            unlabeled.append(name)
            factors[i] = _UNLABELED.get(str(unlabeled_units or "").strip().lower(), np.nan)
        else:
            factors[i] = 1.0
    if unlabeled and str(unlabeled_units or "").strip().lower() not in _UNLABELED:
        raise ValueError(f"{path.name}: channels {unlabeled} have no physical dimension in the EDF header; pass unlabeled_units ('uV', 'mV' or 'V').")
    return raw.get_data() * factors[:, None], list(raw.ch_names), float(raw.info["sfreq"])


def prepare_recording(data_uv, names, rate_hz, line_freq_hz=50.0, bad_channels=()):
    """The research pipeline's processed sample for one recording that ends at the awakening.
    bad_channels: 1-based positions among the EEG channels, as in the DREAM record tables ('Bad channels: 1 4 5').
    Raises RecordingExcluded where the research ingestion excluded a recording."""
    data_uv = np.asarray(data_uv, np.float64)
    names = list(names)
    if bad_channels:
        eeg_positions = [i for i, n in enumerate(names) if is_eeg_channel(n)]
        drop = {eeg_positions[b - 1] for b in bad_channels if 1 <= b <= len(eeg_positions)}
        keep = [i for i in range(len(names)) if i not in drop]
        data_uv, names = data_uv[keep], [names[i] for i in keep]
    canon, _xyz, resolved = resolve_montage(names)
    if not resolved.any():
        raise RecordingExcluded("no-resolvable-eeg-channels")
    eeg_uv = data_uv[resolved]
    canon = [n for n, k in zip(canon, resolved) if k]
    if len({n.casefold() for n in canon}) != len(canon):
        raise ValueError("duplicate channels after montage resolution; give each derivation once")
    target = PREPROCESSING["target_rate_hz"]
    raw_mask, dropout = art.artifact_mask(eeg_uv, rate_hz, line_freq_hz=line_freq_hz, config=ARTIFACTS)
    processed, prov = pre.preprocess(eeg_uv, rate_hz, line_freq_hz, PREPROCESSING)
    mask = pre.resample_mask(raw_mask, rate_hz, target)
    if mask.shape[1] != processed.shape[1]:
        width = min(mask.shape[1], processed.shape[1])
        mask, processed = mask[:, :width], processed[:, :width]
    awake = min(int(round(data_uv.shape[1] * target / rate_hz)), processed.shape[1])
    processed, mask = processed[:, :awake], mask[:, :awake]
    lead = processed.shape[1] % int(round(target))
    processed, mask = processed[:, lead:], mask[:, lead:]
    awake = processed.shape[1]
    channel_mask = ~dropout
    start = awake - PRIMARY_SECONDS * int(round(target))
    if start < 0:
        raise RecordingExcluded("primary-window-unavailable")
    usable = art.usable_seconds(mask[:, start:awake], channel_mask, target, ARTIFACTS)
    if usable < ARTIFACTS["min_usable_seconds_primary"]:
        raise RecordingExcluded(f"insufficient-usable-signal:{usable:.0f}s")
    resampled = pre.resample_poly(eeg_uv, rate_hz, target)
    resampled = resampled[:, lead:min(resampled.shape[1], lead + processed.shape[1])]
    if resampled.shape[1] < processed.shape[1]:
        resampled = np.pad(resampled, ((0, 0), (0, processed.shape[1] - resampled.shape[1])), mode="edge")
    quality = art.quality_features(resampled, mask, target, line_freq_hz, config=ARTIFACTS)
    return dict(eeg=processed.astype(np.float32), scale=prov["channel_scale"], names=canon, channel_mask=channel_mask, quality=quality.astype(np.float32),
                awakening_sample=awake)


def known_channels(names):
    """Indices of channels that have a position in the encoder's electrode bank (others are dropped, never guessed)."""
    keep = []
    for i, n in enumerate(names):
        try:
            _decoder.reve_positions([str(n)])
            keep.append(i)
        except KeyError:
            pass
    return keep


def absolute_segment(sample, average_reference=False):
    """Up to 118 s ending 2 s before the estimated arousal, in microvolts (the stored signal times each channel's scale).
    average_reference: subtract the mean over channels - the research convention for scalp caps; headband derivations
    keep their recorded reference. -> (signal [channels, samples at 100 Hz], channel names)."""
    k = np.flatnonzero(sample["channel_mask"])
    names = np.array(sample["names"])
    k = k[known_channels(names[k])]
    end = int(sample["awakening_sample"]) - 100 * arousal_seconds(sample["quality"]) - 200
    x = sample["eeg"][k, max(0, end - SEGMENT_SAMPLES):end].astype(np.float64) * sample["scale"][k, None]
    if average_reference:
        x = x - x.mean(0, keepdims=True)
    return x, list(names[k])
