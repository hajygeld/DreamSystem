"""Home replay. Read one query using exactly its supplied past, under many assignments."""

from __future__ import annotations

import runpy
from functools import lru_cache

import numpy as np
from dreamsystem import query_weights
from dreamsystem.reading import Person, residualise

from . import ROOT


def filters():
    with np.load(ROOT / "release/data/pipeline_assets.npz") as z:
        return z["f6"]


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-30)


def early(heads):
    """Input [draw, recording, head, feature]. Only these records enter centring."""
    return unit(unit(heads - heads.mean(axis=1, keepdims=True)).sum(2))


@lru_cache(maxsize=1)
def frozen_ensemble():
    # Load the frozen NumPy function without initializing the GPU package or MNE.
    return runpy.run_path(str(ROOT / "release/dreamsystem/pipeline/_ensemble_contract.py"))[
        "ensemble"
    ]


def personal_reader(bank, heads, views, order, stage, f):
    """Build the EEG-only reader on the permitted history and one new night."""
    n = len(bank)
    if np.any(order[:-1] >= order[-1]):
        raise ValueError("only earlier calibration is allowed")
    x = bank.copy()
    v = frozen_ensemble()(heads.transpose(1, 0, 2), np.zeros(n), True) @ f
    for j, (a, b) in enumerate(views["early"]):
        x[:, a:b] = v[:, 2 * j : 2 * j + 2]
    return Person(residualise(x), views, order, stage)


def direct(bank, heads, views, order, stage, coords, f):
    """Use the actual new-person code with no data on the other query."""
    n = len(bank)
    if coords.shape != (n - 1, 2):
        raise ValueError("only earlier calibration is allowed")
    model = personal_reader(bank, heads, views, order, stage, f)
    result, support = model.read_night(
        n - 1, np.vstack((coords, [np.nan, np.nan])), np.arange(n) < n - 1, "earlier_reports_only"
    )
    np.testing.assert_array_equal(support, np.arange(n - 1))
    return result


def relations(grams, order, stage):
    """Batched frozen kernels. The requested state selects one plane per view."""
    batch, blocks, n, _ = grams.shape
    a, b = np.triu_indices(n, 1)
    energy = np.maximum(0.0, np.diagonal(grams, axis1=-2, axis2=-1))
    dot = grams[:, :, a, b]
    norm = np.sqrt(energy) + 1e-9
    scale = np.sqrt(energy + np.median(energy, axis=2, keepdims=True)) + 1e-9
    sq = np.maximum(0.0, energy[:, :, a] + energy[:, :, b] - 2 * dot)
    positive = sq > 1e-30
    safe = np.where(positive, sq, np.nan)
    safe[~positive.any(2)] = 1.0
    gaussian = np.exp(-sq / (2 * np.nanmedian(safe, axis=2, keepdims=True)))
    values = np.stack(
        (
            dot / (norm[:, :, a] * norm[:, :, b]),
            dot,
            gaussian,
            dot / (scale[:, :, a] * scale[:, :, b]),
        ),
        axis=2,
    )
    pairs = len(a)
    design = np.column_stack((np.ones(pairs), abs(order[a] - order[b]), stage[a] != stage[b]))
    design[:, 1] /= max(1e-9, design[:, 1].std())
    flat = values.reshape(-1, pairs)
    flat -= (design @ np.linalg.lstsq(design, flat.T, rcond=None)[0]).T
    flat /= np.maximum(1e-9, flat.std(-1, keepdims=True))
    pooled = values[:, -5:].mean(1, keepdims=True)
    pooled /= np.maximum(1e-9, pooled.std(-1, keepdims=True))
    result = np.zeros((batch, blocks - 4, 4, n, n))
    result[:, :, :, a, b] = np.concatenate((values[:, :-5], pooled), axis=1)
    return result + result.swapaxes(-2, -1)


def directions(bank, heads, views, order, stage, coords, f):
    """Each draw already contains only past EEGs followed by one query EEG."""
    m, n, _ = bank.shape
    if (
        n < 4
        or not np.isfinite(order).all()
        or coords.shape != (n - 1, 2)
        or np.any(order[:-1] >= order[-1])
    ):
        raise ValueError("need three or more earlier records and one query")
    state = {"N1": 0, "N2": 1, "N3": 1, "REM": 2}[stage[-1]]
    early_view = early(heads) @ f[:, 2 * state : 2 * state + 2]
    parts = []
    for name, blocks in views.items():
        if name == "head_relations":
            continue
        a, b = blocks[0 if len(blocks) == 1 else state]
        parts.append(early_view if name == "early" else bank[:, :, a:b])
    parts.extend(bank[:, :, a:b] for a, b in views["head_relations"][state::3])
    grams = []
    # Repeat the two centring operations in residualise and relation.
    for x in parts:
        x = x - x.mean(1, keepdims=True)
        x -= x.mean(1, keepdims=True)
        grams.append(x @ x.swapaxes(-2, -1))
    rel = relations(np.stack(grams, axis=1), order, stage)
    # All stage planes are already selected. Use the original nine solvers.
    planes = rel.reshape(-1, n, n)
    size = len(planes)
    w = query_weights(
        planes, np.arange(size), np.tile(np.arange(n - 1), (size, 1)), np.full((size, 1), n - 1)
    )
    w /= np.maximum(abs(w).sum(-1, keepdims=True), 1e-12)
    avg = w.mean(0).reshape(m, len(views), 4, n - 1).mean(2)
    avg -= avg.mean(-1, keepdims=True)
    return avg.mean(1) @ (coords - coords.mean(0))
