"""Reproduce the planted cues and the home subset of the five-field test."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from dreamsystem import SEEN, load

from . import winner
from .diagnostic import analyze

DATA = Path(__file__).resolve().parent / "data"
FIELDS = (0, 1, 2, 3, 5)
DURATIONS = (3, 6)


@dataclass(frozen=True)
class Cases:
    owner: np.ndarray
    order: np.ndarray
    stage: np.ndarray
    ratings: np.ndarray
    q: np.ndarray

    @property
    def mask(self):
        return (self.owner[self.q, None] == self.owner[None, :]) & (
            self.order[None, :] < self.order[self.q, None]
        )

    @property
    def truth(self):
        return self.ratings[self.q] >= 2


def pick(scores):
    """Apply the same tie rule to diary, EEG and control predictions."""
    return np.array(FIELDS)[winner(scores[..., list(FIELDS)])]


def hits(truth, choices):
    return truth[np.arange(len(truth)), choices]


def coefficients(design):
    """Ridge partial slopes over calibration recordings. Drop the two nuisance rows."""
    x = design - design.mean(0)
    coef = np.linalg.solve(x.T @ x + np.eye(x.shape[1]), x.T)[:6]
    coef[np.ptp(design[:, :6], axis=0) == 0] = 0
    return coef / np.maximum(np.linalg.norm(coef, axis=1, keepdims=True), 0.5)


def prior_from_mean(mean, count):
    power = mean / 3 * count[:, None]
    return np.log((power + 0.5) / (count[:, None] - power + 0.5))


def make_design(c, q, s):
    return np.column_stack(
        [c.ratings[s] / 3, c.stage[s] == c.stage[q], np.log1p(c.order[q] - c.order[s])]
    )


def inputs(c):
    prefixes = []
    history = c.mask
    means = []
    for q, keep in zip(c.q, history, strict=True):
        s = np.flatnonzero(keep)
        design = make_design(c, q, s)
        prefixes.append((q, s, design, coefficients(design)))
        # Read only the allowed diary rows. The dense mask product also
        # triggered a native crash on the Windows OpenBLAS Haswell path.
        means.append(c.ratings[s].mean(axis=0))
    prior = prior_from_mean(np.stack(means), history.sum(axis=1))
    return prefixes, prior


def cosine(x, y):
    """Cosines on the intersection of actually available coordinates for each time pair."""
    fx, fy = np.isfinite(x), np.isfinite(y)
    a, b = np.where(fx, x, 0), np.where(fy, y, 0)
    dot = a @ b.T
    length = np.sqrt(((a * a) @ fy.T.astype(float)) * (fx.astype(float) @ (b * b).T))
    return np.divide(dot, length, out=np.full_like(dot, np.nan), where=length > 1e-12)


def centered(matrix):
    """Keep relative event strength. Do not force every comparison to unit energy."""
    ok = np.isfinite(matrix)
    if not ok.any():
        return matrix.copy()
    observed = matrix[ok]
    scale = max(0.02, np.median(abs(observed - np.median(observed))) * 1.4826)
    v = np.where(ok, matrix, 0.0)
    row = v.sum(1, keepdims=True) / ok.sum(1, keepdims=True).clip(min=1)
    col = v.sum(0, keepdims=True) / ok.sum(0, keepdims=True).clip(min=1)
    return np.where(ok, (matrix - row - col + observed.mean()) / scale, np.nan)


def integral(x):
    """Summed area table with an explicit top and left zero border."""
    a = np.zeros((*x.shape[:-2], x.shape[-2] + 1, x.shape[-1] + 1), dtype=float)
    a[..., 1:, 1:] = x.cumsum(-1, dtype=float).cumsum(-2)
    return a


def rectangles(a, d):
    return a[..., d:, d:] + a[..., :-d, :-d] - a[..., :-d, d:] - a[..., d:, :-d]


def mass(x):
    """Average exp evidence over every valid start on both sides, separately per duration."""
    available = np.isfinite(x)
    full = available.all()
    areas = integral(np.where(available, x, 0.0) if not full else x)
    validity = None if full else integral(available)
    result = []
    for d in DURATIONS:
        if min(x.shape[-2:]) < d:
            result.append(np.full(x.shape[:-2], np.nan))
            continue
        values = np.clip(rectangles(areas, d) / d, -20, 20)
        if full:
            result.append(np.log(np.exp(values).mean((-2, -1))))
        else:
            ok = rectangles(validity, d) == d * d
            count = ok.sum((-2, -1))
            total = np.where(ok, np.exp(values), 0.0).sum((-2, -1))
            result.append(
                np.where(count > 0, np.log(np.maximum(total, 1e-30) / np.maximum(count, 1)), np.nan)
            )
    return np.stack(result, axis=-1)


def time_indices(n, valid, count, seed):
    """One order per recording per draw, shared by paths and every reference pair."""
    rng = np.random.default_rng([7401, seed])
    ix = np.tile(np.arange(n), (count + 1, 1))
    for group in np.unique(valid):
        slots = np.flatnonzero(valid == group)
        if group and len(slots) > 1:
            ix[1:, slots] = slots[rng.random((count, len(slots))).argsort(1)]
    return ix


def compare_times(matrix, left, right):
    """Only omit leading padding. Permutations preserve availability groups."""
    if not np.isfinite(matrix).any():
        return np.full((len(left), len(DURATIONS)), np.nan)
    x = centered(matrix)
    return mass(x[left[:, :, None], right[:, None, :]])


def predict(prior, pre, edges, index, moves):
    """Batch over controls. All slopes refer to strictly earlier ratings."""
    scores = []
    for i, (q, s, design, w) in enumerate(pre):
        rows = index[moves[:, q, None], moves[:, s]]
        if np.any(rows < 0):
            raise ValueError("missing directed edge")
        values = edges[np.arange(len(moves))[:, None] if len(edges) > 1 else 0, rows]
        # [draw, reference, path, duration]. Remove missing reference edges
        # before centering the design, and discard empty paths.
        flat = values.transpose(0, 2, 3, 1).reshape(-1, len(s))
        ok = np.isfinite(flat)
        estimates = np.zeros((len(flat), 6))
        valid = ok.sum(1) >= 2
        if ok.all():
            estimates = flat @ w.T
        else:
            patterns, inv = np.unique(ok, axis=0, return_inverse=True)
            for k, select in enumerate(patterns):
                if select.sum() < 2:
                    continue
                use = inv.reshape(-1) == k
                estimates[use] = flat[np.ix_(use, select)] @ coefficients(design[select]).T
        shape = (len(moves), *values.shape[2:])
        ok = valid.reshape(shape)
        v = estimates.reshape(*shape, 6)
        by_path = v.sum(2) / ok.sum(2).clip(min=1)[..., None]
        combined = by_path.sum(1) / ok.any(2).sum(1, keepdims=True).clip(min=1)
        scores.append(np.concatenate([combined[:, None], by_path], axis=1) + prior[i])
    return np.stack(scores, axis=1)


def example(balanced=True, cue=True):
    # Same random stream as module 73; the second design samples later fields IID.
    rng = np.random.default_rng(73021)
    owner = np.repeat(np.arange(12), 15)
    order = np.tile(np.arange(15), 12)
    q = np.flatnonzero(order >= 10)
    cls = np.concatenate([rng.permutation(FIELDS) for _ in range(36)])
    if not balanced:
        cls[q] = np.random.default_rng(74009).choice(FIELDS, len(q))
    labels = 3 * np.eye(6)[cls]
    c = Cases(owner, order, np.repeat("N2", len(owner)), labels, q)
    values = []
    for _ in range(2):
        x = rng.normal(size=(len(owner), 30, 32))
        patterns = rng.normal(size=(12, 6, 32))
        for i in range(len(owner)):
            start = rng.integers(0, 25)
            if cue:
                x[i, start : start + 6] += patterns[owner[i], cls[i]] * 3
        values.append(x - x.mean(1, keepdims=True))
    return c, values


def simulation(balanced, cue):
    c, values = example(balanced, cue)
    pre, prior = inputs(c)
    n = len(c.order)
    rows = np.array([time_indices(30, np.ones(30), 19, i) for i in range(n)])
    paths = []
    index = np.full((n, n), -1)
    for i, s, *_ in pre:
        for j in s:
            index[i, j] = len(paths)
            paths.append(
                np.stack(
                    [compare_times(cosine(x[i], x[j]), rows[i], rows[j]) for x in values], axis=1
                )
            )
    edges = np.stack(paths, axis=1)
    moves = np.tile(np.arange(n), (20, 1))
    scores = predict(prior, pre, edges, index, moves)[:, :, 0]
    flat = predict(prior, pre, np.zeros_like(edges[:1]), index, moves[:1])[0, :, 0]
    np.testing.assert_allclose(flat, prior)
    counts = hits(c.truth, pick(scores)).sum(1)
    return {
        "n": len(c.q),
        "observed": int(counts[0]),
        "prior": int(hits(c.truth, pick(prior)).sum()),
        "scrambled_median": float(np.median(counts[1:])),
        "scrambled": counts[1:].tolist(),
    }


def home():
    ds = load()
    mask = (ds.person[:, None] == ds.person[None, :]) & (ds.order[:, None] > ds.order[None, :])
    q = np.flatnonzero(mask.sum(1) >= 2)
    c = Cases(ds.person, ds.order, ds.stage, ds.ratings[:, SEEN].astype(float), q)
    with np.load(DATA / "home_events.npz", allow_pickle=False) as z:
        pairs = z["pairs"]
        edges = z["edges"]
        moves = z["moves"]
    n = len(ds.x)
    np.testing.assert_array_equal(
        pairs, np.argwhere(np.triu(ds.person[:, None] == ds.person[None, :], 1))
    )
    np.testing.assert_array_equal(np.sort(moves, axis=1), np.tile(np.arange(n), (199, 1)))
    np.testing.assert_array_equal(ds.person[moves], np.broadcast_to(ds.person, moves.shape))
    np.testing.assert_array_equal(ds.stage[moves], np.broadcast_to(ds.stage, moves.shape))
    np.testing.assert_array_equal(moves[0], np.arange(n))
    index = np.full((n, n), -1)
    a, b = pairs.T
    index[a, b] = index[b, a] = np.arange(len(pairs))
    pre, prior = inputs(c)
    recording = predict(prior, pre, edges[:1], index, moves)[:, :, 0]
    timed = predict(prior, pre, edges, index, np.tile(np.arange(n), (100, 1)))[:, :, 0]
    np.testing.assert_allclose(recording[0], timed[0], atol=1e-10)
    all_runs = np.concatenate((recording, timed[1:]))
    ok = hits(c.truth, pick(all_runs)).sum(1)
    controls = (ok[1:199:2], ok[2:199:2], ok[199:])
    counts = [int((draws >= ok[0]).sum()) for draws in controls]
    previous = (mask[q].astype(int) @ (c.ratings >= 2)) > 0
    hindsight = analyze(
        prior[:, FIELDS],
        all_runs[:, :, FIELDS],
        c.truth[:, FIELDS],
        previous[:, FIELDS],
        np.ones(len(q), dtype=bool),
    )
    return {
        "observed": int(ok[0]),
        "fixed_outdoors": int(c.truth[:, 0].sum()),
        "control_counts": counts,
        "controls": [(1 + count) / (1 + len(draws)) for count, draws in zip(counts, controls)],
        "diagnostic": hindsight,
    }


def check_home(observed, expected):
    """Check counts exactly and compare derived probabilities to rounding precision."""
    for key in ("observed", "fixed_outdoors", "control_counts"):
        if observed[key] != expected[key]:
            raise ValueError(f"Home detail {key} changed: {observed[key]}")
    np.testing.assert_allclose(observed["controls"], expected["controls"], rtol=0, atol=1e-12)
    for key, value in expected["diagnostic"].items():
        actual = observed["diagnostic"][key]
        if isinstance(value, dict):
            np.testing.assert_allclose(
                [actual["mean"], actual["p"]], [value["mean"], value["p"]], rtol=0, atol=1e-12
            )
        elif actual != value:
            raise ValueError(f"Home diagnostic {key} changed: {actual}")


def run():
    expected = json.loads((DATA / "checks.json").read_text(encoding="utf-8"))
    print("\nExploratory reconstruction checks")
    for name, balanced, cue in (
        ("original", True, True),
        ("independent", False, True),
        ("no_cue", False, False),
    ):
        result = simulation(balanced, cue)
        if result != expected[name]:
            raise ValueError(f"Artificial check changed: {name}")
        print(
            f"  Artificial {name}: {result['observed']}/{result['n']}, time scramble median {result['scrambled_median']:g}"
        )
    observed = home()
    check_home(observed, expected["home"])
    print("  Control p (shuffle, shift, timing):", *observed["controls"])
    d = observed["diagnostic"]
    print(
        f"  Home reports: {observed['observed']}/{d['n']} supported. Diary {d['personal_mean']}, always outdoors {observed['fixed_outdoors']}."
    )
    print(
        f"  Hindsight only: {d['inaccessible']}/{d['opportunities']} diary errors unreachable by changing one EEG weight."
    )
    print("  The six-study analysis is summarized only.")
