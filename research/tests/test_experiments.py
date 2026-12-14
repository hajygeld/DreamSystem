"""Cross-check the extended analyses without needing the private source datasets."""

from __future__ import annotations

import json
import sys
from collections import Counter
from itertools import permutations
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "release")]
from dreamsystem import load
from experiments import checks


def test_exact_counts_against_exhaustive_tied_orders():
    y = [0, 0, 1, 2, 2]
    wins = Counter(
        sum(a < b for i, a in enumerate(r) for b in r[i + 1 :]) for r in set(permutations(y))
    )
    for k in range(9):
        labs = {"test": {"concordant": k, "pairs": 8, "tie_sizes": [[[2, 1, 2], 1]]}}
        got = checks.exact_concordance(labs)
        assert got == (k, 8, sum(v for j, v in wins.items() if j >= k) / sum(wins.values()))


def test_tie_counts_cannot_change_the_denominator():
    with pytest.raises(ValueError, match="Inconsistent"):
        checks.exact_concordance(
            {"test": {"concordant": 2, "pairs": 3, "tie_sizes": [[[1, 2], 1]]}}
        )


def test_cross_study_summary():
    data = json.loads((checks.DATA / "richness.json").read_text(encoding="utf8"))
    assert checks.exact_concordance(data["proxy"]) == pytest.approx((295, 482, 0.0005037), abs=5e-8)
    assert checks.exact_concordance(data["elements"]) == pytest.approx(
        (159, 255, 0.0017620), abs=5e-8
    )
    checks.aggregate()


def test_cohorts_and_feature_shapes():
    ds = load()
    groups = {"full": (87, 13), "frontal": (80, 12), "posterior": (74, 11)}
    with np.load(checks.DATA / "recordings.npz", allow_pickle=False) as z:
        allowed = set()
        for label, (n, people) in groups.items():
            keys = [label + "_rows", label + "_operator"]
            rows = z[keys[0]]
            part = checks.subset(ds, rows, z[keys[1]])
            assert (len(part.x), part.n_people) == (n, people)
            assert set(part.sample_id) <= set(ds.sample_id)
            assert len(part.pair_a) == checks.DENOMINATORS[label][0]
            assert np.all(part.person[part.pair_a] == part.person[part.pair_b])
            assert np.all(part.cell[part.pair_a] == part.cell[part.pair_b])
            assert np.allclose(part.operator.sum(axis=1), 0, atol=1e-12)
            allowed.update(keys)
            for condition in checks.CREDITS[label]:
                assert z[condition].shape == part.x.shape
                allowed.add(condition)
        assert allowed == set(z.files)
    with pytest.raises(ValueError, match="unique"):
        checks.subset(ds, np.array([0, 0, 2, 3]), np.eye(4))
