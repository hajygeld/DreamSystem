"""Tests of the release package. Run from the release folder:  python -m pytest -q"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import dreamsystem as D  # noqa: E402
from dreamsystem.evaluate import _calibration, person_kernels, statement_predictions  # noqa: E402
from dreamsystem.reading import Person  # noqa: E402


@pytest.fixture(scope="module")
def ds():
    return D.load()


@pytest.fixture(scope="module")
def observed(ds):
    return D.score(ds)


def test_inputs_have_the_declared_shape(ds):
    assert ds.n_people == 13 and len(ds.x) == 87 and len(ds.pair_a) == 140
    assert ds.operator.shape == (87, 87) and ds.coords.shape == (87, 2) and ds.ratings.shape == (87, 10)
    assert len(ds.views) == 15 and all(0 <= a < b <= ds.x.shape[1] for blocks in ds.views.values() for a, b in blocks)
    assert set(np.unique(ds.ratings)) <= {0.0, 1.0, 2.0, 3.0}
    # every pair is two nights of one person in the same sleep stage
    assert (ds.person[ds.pair_a] == ds.person[ds.pair_b]).all() and (ds.stage[ds.pair_a] == ds.stage[ds.pair_b]).all()


def test_observed_scores_equal_the_recorded_values(observed):
    expected = json.loads((HERE / "expected.json").read_text())
    for name, want in expected["score"].items():
        assert observed[name]["n"] == want["n"], name
        assert observed[name]["correct"] == pytest.approx(want["correct"], abs=1e-9), name
    for name, want in expected["by_people"].items():
        assert observed[name]["by_people"] == pytest.approx(want, abs=5e-4), name


def test_headline_numbers(observed):
    assert observed["pair_matching/earlier_reports_only"]["score"] == pytest.approx(47 / 63)
    assert observed["pair_profile_seen/all_other_reports"]["score"] == pytest.approx(91.5 / 136)
    assert observed["single_night/earlier_reports_only"]["by_people"] == pytest.approx(0.6718, abs=5e-4)


def test_statement_test_matches_the_record(ds):
    expected = json.loads((HERE / "expected.json").read_text())["statement_test"]
    got = D.statement_test(ds)
    for cond, want in expected.items():
        assert {k: got[cond][k] for k in want} == want


def test_whole_report_and_curve_values(observed, ds):
    expected = json.loads((HERE / "expected.json").read_text())
    curve = D.calibration_curve(ds)
    for k, want in expected["calibration_curve"].items():
        assert curve[int(k)]["score"] == pytest.approx(want, abs=5e-5)


def test_calibration_never_contains_the_scored_nights():
    order = np.array([3.0, 1.0, 7.0, 5.0, 9.0])
    for cond in D.CONDITIONS:
        for exclude in ((0,), (2, 3), (4, 1)):
            s = _calibration(order, exclude, cond)
            assert not set(s) & set(exclude)
    past = _calibration(order, (2, 3), "earlier_reports_only")
    assert set(past) == {0, 1} and (order[past] < 5.0).all()  # strictly earlier than both nights of the pair


def test_a_nights_own_labels_never_change_its_own_statements(ds):
    # held-out rule of the description-level test: flipping one night's own annotation must not move its own statement
    for cond in D.CONDITIONS:
        rows, _, eeg, _ = statement_predictions(ds, cond, people=[1])[0]
        for i, r in enumerate(rows):
            for k in D.SEEN:
                rt = ds.ratings.copy()
                rt[r, k] = 0 if rt[r, k] >= 2 else 3
                _, _, again, _ = statement_predictions(ds, cond, ratings=rt, people=[1])[0]
                assert again[i, k] == eeg[i, k], (cond, int(r), k)


def test_a_nights_own_report_never_changes_its_reading(ds):
    residual = ds.operator @ ds.x
    for p in (0, 5):
        rows = ds.rows(p)
        person = Person(residual[rows], ds.views, ds.order[rows], ds.stage[rows])
        known = np.ones(len(rows), bool)
        for q in range(len(rows)):
            moved = ds.coords[rows].copy()
            moved[q] = [9.0, -9.0]
            for cond in D.CONDITIONS:
                a, _ = person.read_night(q, ds.coords[rows], known, cond)
                b, _ = person.read_night(q, moved, known, cond)
                assert (a is None and b is None) or np.array_equal(a, b)


def test_new_person_reading_reproduces_the_benchmark(ds, observed):
    residual = ds.operator @ ds.x
    for cond in D.CONDITIONS:
        pairs, nights = [], []
        for p in range(ds.n_people):
            rows = ds.rows(p)
            check = Person(residual[rows], ds.views, ds.order[rows], ds.stage[rows]).self_check(ds.coords[rows], np.ones(len(rows), bool), cond)
            pairs += [h for *_, h in check["pairs"]]
            nights += [h for _, h in check["nights"]]
        assert (sum(pairs), len(pairs)) == (observed[f"pair_matching/{cond}"]["correct"], observed[f"pair_matching/{cond}"]["n"])
        assert (sum(nights), len(nights)) == (observed[f"single_night/{cond}"]["correct"], observed[f"single_night/{cond}"]["n"])


def test_weights_are_centred(ds):
    rows = ds.rows(0)
    kernels = person_kernels(ds, ds.operator @ ds.x, rows)
    n = len(rows)
    support = np.array([[k for k in range(n) if k not in (0, 1)]])
    w = D.ensemble_weights(kernels, ds.state[rows][[0]], support, np.array([[0, 1]]))
    assert w.shape == (1, 2, n - 2)
    assert np.allclose(w.sum(-1), 0, atol=1e-10)  # centred over the calibration set


def test_reassignment_stays_inside_person_stage_session_cells(ds):
    rng = np.random.default_rng(0)
    for kind in ("shuffle", "shift"):
        perm = D.reassignment(ds, kind, rng)
        assert sorted(perm) == list(range(len(ds.x)))
        assert (ds.cell[perm] == ds.cell).all() and (ds.person[perm] == ds.person).all() and (ds.stage[perm] == ds.stage).all()


def test_identity_assignment_is_the_observed_score(ds, observed):
    again = D.score(ds, np.arange(len(ds.x)))
    assert all(again[k]["correct"] == observed[k]["correct"] for k in observed)


def test_a_reassignment_changes_the_score(ds, observed):
    perm = D.reassignment(ds, "shuffle", np.random.default_rng(1))
    moved = D.score(ds, perm)
    assert any(moved[k]["correct"] != observed[k]["correct"] for k in observed)


def test_p_value():
    assert D.p_value(0.9, [0.1, 0.2, 0.3]) == pytest.approx(0.25)
    assert D.p_value(0.2, [0.1, 0.2, 0.3]) == pytest.approx(0.75)
