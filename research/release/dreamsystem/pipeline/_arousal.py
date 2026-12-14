# Vendored unchanged from scripts/explore/arousal_onset.py (research repository) by scripts/build_release_pipeline.py - do not edit here.
"""Label-blind awakening alignment: where does each recording's arousal begin?

Processed DREAM samples end where the package says the awakening is, but packages differ: De Gennaro's files
run ~20 s past the experimenter's call (the subject wakes and answers), Turku / LODE / young adults hold 2-3 s
of arousal, DATA1 / Kumral stop before it. Each sample stores the unfiltered robust log variance per 1-s patch
(quality_features[..., 2]); the arousal onset is the earliest patch in the last 60 s from which the median over
channels stays above the recording's sleep baseline (median of the patches before that last minute) + 0.3
until the end. Returns seconds between the onset and the segment end (0 = no arousal inside the segment).
"""

from __future__ import annotations

import numpy as np


def arousal_seconds(quality_features, search_s=60, rise=0.3):
    a = np.median(quality_features[:, :, 2], 0)
    if len(a) < search_s + 10:
        base = np.median(a[: max(5, len(a) // 3)])
        search_s = min(search_s, len(a) - 5)
    else:
        base = np.median(a[:-search_s])
    above = a[-search_s:] > base + rise
    # suffix that stays above: count trailing True run, allowing single-patch dips
    run, k = 0, len(above) - 1
    while k >= 0 and (above[k] or (k > 0 and above[k - 1] and run > 0)):
        run += 1
        k -= 1
    return int(run)
