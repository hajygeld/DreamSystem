"""The numbers in the worked example must follow the same path as the study results."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "release")]

from dreamsystem import load
from dreamsystem.core import KERNELS, SOLVERS
from morning.analysis import reference, tasks
from morning.replay import load_features
from trace_pair import predict_pair


@pytest.fixture(scope="module")
def study():
    ds = load()
    return ds, tasks(ds)[0], load_features(ds)


def test_architecture_counts(study):
    ds, _, _ = study
    assert (len(ds.views), len(KERNELS), len(SOLVERS)) == (15, 4, 9)
    assert ds.x.shape == (87, 3711)
    assert ds.coords.shape == (87, 2)


@pytest.mark.parametrize("separate", [False, True])
def test_report_access_and_weights(study, separate):
    ds, pairs, bank = study
    pair = pairs[7]
    _, query, history = pair
    source = bank if separate else None
    w, pred = predict_pair(ds, pair, separate=source)
    np.testing.assert_allclose(w.sum(axis=1), 0, atol=1e-12)
    # Everything except the permitted diary is unavailable.
    masked = np.full_like(ds.coords, np.nan)
    masked[list(history)] = ds.coords[list(history)]
    for got, expected in zip(
        predict_pair(replace(ds, coords=masked), pair, separate=source), (w, pred), strict=True
    ):
        np.testing.assert_allclose(got, expected, rtol=0, atol=1e-12)
    # The weights remain fixed when an earlier report changes.
    masked[history[0], 0] += 1
    changed_w, changed_pred = predict_pair(replace(ds, coords=masked), pair, separate=source)
    np.testing.assert_allclose(changed_w, w)
    np.testing.assert_allclose(changed_pred[:, 0] - pred[:, 0], w[:, 0])
    np.testing.assert_allclose(changed_pred[:, 1], pred[:, 1])
    if not separate:
        np.testing.assert_allclose(pred, reference(ds, [pair], [])[query], atol=1e-10)


def test_same_night_different_partner(study):
    ds, pairs, bank = study
    results = []
    for i, expected_margin in [(8, 0.002203632), (10, -0.0003432624)]:
        pair = pairs[i - 1]
        _, (a, b), h = pair
        assert list(ds.order[list(h)]) == [3, 4, 5]
        weights, preds = predict_pair(ds, pair, separate=bank)
        margin = (preds[0] - preds[1]) @ (ds.coords[a] - ds.coords[b])
        assert margin == pytest.approx(expected_margin, abs=1e-9)
        results.append((weights[0], preds[0]))
    for x, y in zip(*results, strict=True):
        np.testing.assert_allclose(x, y, rtol=0, atol=1e-12)
    np.testing.assert_allclose(results[0][0], [-0.014591, 0.155263, -0.140672], atol=5e-7)


def test_insufficient_history(study):
    ds, pairs, bank = study
    with pytest.raises(ValueError, match="three earlier"):
        predict_pair(ds, pairs[0], separate=bank)
