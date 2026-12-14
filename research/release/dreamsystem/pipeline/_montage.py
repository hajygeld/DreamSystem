# Vendored unchanged from src/sparsedream/signal/montage.py (research repository) by scripts/build_release_pipeline.py - do not edit here.
"""Electrode-name normalization and standard head coordinates (spec section 26).

Coordinates come from MNE's ``standard_1005`` template montage and are
normalized to the unit sphere. A channel whose name cannot be resolved to
an exact standard location has no coordinate; per the specification this
invalidates the sample for the variable-montage model (no interpolation,
no guessing).

A small embedded fallback table covers the common 10-20 set so that unit
tests and coordinate-dependent logic do not require the MNE data files.
"""

from __future__ import annotations

import functools
import re

import numpy as np

# Synonyms between older 10-20 names and 10-10 names, plus mastoid aliases.
_SYNONYMS = {
    "T3": "T7",
    "T4": "T8",
    "T5": "P7",
    "T6": "P8",
    "M1": "A1",
    "M2": "A2",
    "PZ": "Pz",
}

_PREFIX_RE = re.compile(r"^(EEG|MEG)[ _\-]?", re.IGNORECASE)
_REFERENCE_RE = re.compile(r"[-_/](A1|A2|M1|M2|REF|LE|AVG|CZ|LM|RM|AV)$", re.IGNORECASE)

# Unit-sphere fallback coordinates (x: left->right, y: posterior->anterior,
# z: inferior->superior), computed from the standard spherical 10-20 layout.
_FALLBACK_POSITIONS: dict[str, tuple[float, float, float]] = {
    "Fp1": (-0.3090, 0.9511, 0.0000),
    "Fp2": (0.3090, 0.9511, 0.0000),
    "Fpz": (0.0000, 1.0000, 0.0000),
    "F7": (-0.8090, 0.5878, 0.0000),
    "F3": (-0.5450, 0.6726, 0.5000),
    "Fz": (0.0000, 0.7071, 0.7071),
    "F4": (0.5450, 0.6726, 0.5000),
    "F8": (0.8090, 0.5878, 0.0000),
    "T7": (-1.0000, 0.0000, 0.0000),
    "C3": (-0.7071, 0.0000, 0.7071),
    "Cz": (0.0000, 0.0000, 1.0000),
    "C4": (0.7071, 0.0000, 0.7071),
    "T8": (1.0000, 0.0000, 0.0000),
    "P7": (-0.8090, -0.5878, 0.0000),
    "P3": (-0.5450, -0.6726, 0.5000),
    "Pz": (0.0000, -0.7071, 0.7071),
    "P4": (0.5450, -0.6726, 0.5000),
    "P8": (0.8090, -0.5878, 0.0000),
    "O1": (-0.3090, -0.9511, 0.0000),
    "Oz": (0.0000, -1.0000, 0.0000),
    "O2": (0.3090, -0.9511, 0.0000),
    "A1": (-0.9877, -0.1564, -0.1564),
    "A2": (0.9877, -0.1564, -0.1564),
}

_NON_EEG_PATTERNS = re.compile(
    r"^(EOG|HEOG|VEOG|LOC|ROC|EMG|CHIN|ECG|EKG|RESP|THERM|FLOW|SAO2|SPO2|"
    r"ABD|THOR|SNORE|PLETH|POS|LEG|PULSE|LIGHT|MARKER|EVENT|STATUS|TRIG)",
    re.IGNORECASE,
)


def is_eeg_channel(raw_name: str) -> bool:
    """False for EOG/EMG/other polysomnography channels (spec 14.6: EEG only)."""
    name = _PREFIX_RE.sub("", raw_name.strip())
    return not bool(_NON_EEG_PATTERNS.match(name))


def normalize_channel_name(raw_name: str) -> str | None:
    """Map a raw channel label to a canonical electrode name, or None.

    Handles vendor prefixes ('EEG F4'), reference suffixes ('F4-M1') and
    10-20 synonyms ('T3' -> 'T7'). Returns None when the label is not an
    EEG electrode or cannot be resolved unambiguously.
    """
    if not is_eeg_channel(raw_name):
        return None
    name = _PREFIX_RE.sub("", raw_name.strip())
    name = _REFERENCE_RE.sub("", name)
    name = name.strip()
    if not name:
        return None
    canonical = name[0].upper() + name[1:].lower() if len(name) > 1 else name.upper()
    # 10-20/10-10 names (Fp1, AFz, TP10) plus 10-5 half-positions with a
    # trailing "h" (C1h, OI2h, PPO9h). Without the "h" form, 52 of the 128
    # Kumral electrodes were silently dropped despite exact standard_1005 entries.
    # Only exact template entries resolve later, so this never guesses a site.
    m = re.match(r"^([A-Za-z]{1,4})(z|\d{1,2})(h?)$", canonical, re.IGNORECASE)
    if not m:
        return None
    prefix, suffix, half = m.group(1), m.group(2), m.group(3).lower()
    canonical = prefix[0].upper() + prefix[1:].lower() + (suffix.lower() if suffix.lower() == "z" else suffix) + half
    upper = canonical.upper()
    for syn_from, syn_to in _SYNONYMS.items():
        if upper == syn_from.upper():
            return syn_to
    return canonical


@functools.lru_cache(maxsize=1)
def _standard_positions() -> dict[str, tuple[float, float, float]]:
    """Full standard_1005 unit-sphere positions via MNE, with embedded fallback."""
    try:
        import mne

        montage = mne.channels.make_standard_montage("standard_1005")
        positions = montage.get_positions()["ch_pos"]
        table: dict[str, tuple[float, float, float]] = {}
        for name, xyz in positions.items():
            v = np.asarray(xyz, dtype=np.float64)
            norm = np.linalg.norm(v)
            if norm > 0:
                v = v / norm
            table[name] = (float(v[0]), float(v[1]), float(v[2]))
        for name, xyz in _FALLBACK_POSITIONS.items():
            table.setdefault(name, xyz)
        return table
    except Exception:
        return dict(_FALLBACK_POSITIONS)


def _lookup(canonical: str) -> np.ndarray | None:
    table = _standard_positions()
    if canonical in table:
        return np.asarray(table[canonical], dtype=np.float32)
    lowered = {k.lower(): k for k in table}
    key = lowered.get(canonical.lower())
    if key is None:
        return None
    return np.asarray(table[key], dtype=np.float32)


def _bipolar_position(raw_name: str) -> tuple[str, np.ndarray] | None:
    """Resolve a bipolar derivation like 'Fp1-O1' between two standard sites.

    Ambulatory devices (e.g. the DREEM headband used by LODE) record
    derivations between two scalp electrodes rather than referenced
    monopolar channels. The derivation's spatial identity is represented
    as the unit-sphere-normalized midpoint of its two electrode
    positions — an exact, documented convention, not interpolation of a
    missing electrode.
    """
    name = _PREFIX_RE.sub("", raw_name.strip())
    if "-" not in name:
        return None
    left, right = (part.strip() for part in name.split("-", 1))
    canonical_left = normalize_channel_name(left)
    canonical_right = normalize_channel_name(right)
    if canonical_left is None or canonical_right is None:
        return None
    pos_left, pos_right = _lookup(canonical_left), _lookup(canonical_right)
    if pos_left is None or pos_right is None:
        return None
    midpoint = (pos_left + pos_right) / 2.0
    norm = float(np.linalg.norm(midpoint))
    if norm < 1e-6:
        return None  # antipodal pair has no meaningful midpoint
    return f"{canonical_left}-{canonical_right}", (midpoint / norm).astype(np.float32)


def channel_position(raw_name: str) -> np.ndarray | None:
    """Unit-sphere coordinate for a raw channel label, or None if unresolvable."""
    canonical = normalize_channel_name(raw_name)
    if canonical is not None:
        pos = _lookup(canonical)
        if pos is not None:
            return pos
    bipolar = _bipolar_position(raw_name)
    if bipolar is not None:
        return bipolar[1]
    return None


def resolve_montage(raw_names: list[str]) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Resolve raw labels to (canonical names, xyz [n,3], resolved_mask [n]).

    Unresolved channels keep their raw name, get a zero coordinate and a
    False mask entry; callers must drop them for the variable-montage
    model (spec section 26: unknown coordinates invalidate the channel).
    """
    names: list[str] = []
    xyz = np.zeros((len(raw_names), 3), dtype=np.float32)
    resolved = np.zeros(len(raw_names), dtype=bool)
    for i, raw in enumerate(raw_names):
        canonical = normalize_channel_name(raw)
        pos = _lookup(canonical) if canonical is not None else None
        if pos is None:
            bipolar = _bipolar_position(raw)
            if bipolar is not None:
                canonical, pos = bipolar
        names.append(canonical if canonical is not None else raw.strip())
        if pos is not None:
            xyz[i] = pos
            resolved[i] = True
    return names, xyz, resolved
