"""Reading one person's nights with the frozen reader - what the release does for a NEW person. NumPy only.

Inputs: the feature bank of the person's recordings (from dreamsystem.pipeline), each night's number and sleep stage,
and the report targets of the nights whose report is known (from dreamsystem.pipeline.text). Outputs:

- for every night WITHOUT a report: the direction in which that night's dream departs from the person's known reports,
  on the two scene coordinates, and the same direction as a ten-dimension content profile ("more food / eating, less
  outdoors ..."), through a map from coordinates to blinded content ratings fitted on the 39 benchmark people's reports;
- a self-check on the person's own nights with reports: every same-stage pair read without its two reports (which
  report belongs to which night), and every night read without its own report (direction of departure) - the two
  benchmark measures, on this person.

Nothing here is fitted on the person's reports; the reports enter only as the known targets that the weights combine."""
import numpy as np

from .core import ensemble_weights, view_kernels

STATE = {"W": 0, "N1": 0, "N2": 1, "N3": 1, "REM": 2}   # kernel plane used for each sleep stage
CONDITIONS = ("all_other_reports", "earlier_reports_only")


def zscore(x):
    """Standardise a design column (missing values take the mean), as the research nuisance design."""
    x = np.asarray(x, float)
    x = np.where(np.isfinite(x), x, np.nanmean(x) if np.isfinite(x).any() else 0.)
    return (x - x.mean()) / (x.std() + 1e-9)


def residualise(x, design=None, others=()):
    """The nuisance step for one person. Every feature is centred within the person. With `others` - other people
    recorded with the SAME device and protocol, as (features, design) pairs - the slope of the features on the design
    columns (e.g. zscore(night number), zscore(clock time)) is fitted on those people only and removed, which is the
    research rule; for a person without such lab-mates the rule reduces to centring alone."""
    x = np.asarray(x, float)
    r = x - x.mean(0)
    if others:
        z = np.concatenate([np.asarray(d, float) for _, d in others])
        v = np.concatenate([np.asarray(xo, float) - np.asarray(xo, float).mean(0) for xo, _ in others])
        r = r - np.asarray(design, float) @ np.linalg.lstsq(z, v, rcond=None)[0]
    return r


def calibration_set(order, known, exclude, condition):
    """Nights whose reports serve as calibration when reading the nights in `exclude`."""
    s = np.array([k for k in np.flatnonzero(known) if k not in exclude], int)
    if condition == "earlier_reports_only":
        s = s[order[s] < min(order[e] for e in exclude)]
    elif condition != "all_other_reports":
        raise ValueError(condition)
    return s


def _hit(margin):
    return 0.5 if abs(margin) < 1e-12 else float(margin > 0)


class Person:
    """One person's recordings under the frozen reader. residual: [n, F] features after residualise(); views: the
    column layout (Headband.views); order: night number of each recording; stage: sleep stage before each awakening."""

    def __init__(self, residual, views, order, stage):
        self.order = np.asarray(order, float)
        self.stage = np.asarray(stage).astype(str)
        unknown = sorted(set(self.stage) - set(STATE))
        if unknown:
            raise ValueError(f"unknown sleep stage(s) {unknown}; use W, N1, N2, N3 or REM")
        if len(self.order) < 4:
            raise ValueError("at least four recordings of the person are needed")
        self.state = np.array([STATE[s] for s in self.stage])
        residual = np.asarray(residual, float)
        self.kernels = {v: view_kernels([residual[:, a:b] for a, b in blocks], self.order, self.stage) for v, blocks in views.items()}

    def weights(self, queries, support):
        """Calibration weights [len(queries), len(support)] (centred over the support)."""
        q = np.array([queries])
        return ensemble_weights(self.kernels, self.state[q[:, 0]], np.asarray(support, int)[None], q)[0]

    def read_night(self, q, coords, known, condition="all_other_reports"):
        """Direction of night q's departure from the known reports, on the two scene coordinates (None if fewer than two
        known reports qualify), and the calibration nights used."""
        s = calibration_set(self.order, known, (q,), condition)
        if len(s) < 2:
            return None, s
        w = self.weights((q,), s)[0]
        return w @ (coords[s] - coords[s].mean(0)), s

    def self_check(self, coords, known, condition="all_other_reports"):
        """The two benchmark measures on this person's nights with reports. Returns dict(pairs=[(a, b, hit)],
        nights=[(q, hit)])."""
        k = np.flatnonzero(known)
        pairs, nights = [], []
        for x_, a in enumerate(k):
            for b in k[x_ + 1:]:
                if self.stage[a] != self.stage[b] or self.stage[a] == "W":   # benchmark pairs: two nights in the same sleep stage
                    continue
                s = calibration_set(self.order, known, (a, b), condition)
                if len(s) < 2:
                    continue
                w = self.weights((a, b), s)
                pairs.append((int(a), int(b), _hit(((w[0] - w[1]) @ coords[s]) @ (coords[a] - coords[b]))))
        for q in k:
            d, s = self.read_night(q, coords, known, condition)
            if d is not None:
                nights.append((int(q), _hit(d @ (coords[q] - coords[s].mean(0)))))
        return dict(pairs=pairs, nights=nights)


def profile(direction, text_map):
    """The coordinate direction as a ten-dimension content profile (in units of each rating's spread)."""
    return np.asarray(direction, float) @ np.asarray(text_map, float)
