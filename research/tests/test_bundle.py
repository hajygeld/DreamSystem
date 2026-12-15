"""Regression checks for the assembled research bundle. No raw files required."""

from __future__ import annotations

import csv
import json
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "release")]

from dreamsystem import load
from morning import DATA
from morning.analysis import collect, predict, read, reference, tasks
from morning.controls import combine
from morning.gallery import describe
from morning.overlap import summarize_overlap
from morning.reader import direct, filters
from morning.replay import load_features, masked_read, verify_histograms
from reconstruction.diagnostic import reachable
from reconstruction.events import Cases, check_home, home, inputs, mass, pick, simulation
from run import verify


def test_checksum_manifest():
    verify(ROOT)


def test_adapter_overlap_accounts_for_all_pair_comparisons():
    with (DATA / "cases.csv").open(encoding="utf-8", newline="") as stream:
        entries = [
            (
                int(row["participant"]),
                bool(int(row["covered"])),
                (float(row["original_hit"]), float(row["independent_hit"] or 0)),
            )
            for row in csv.DictReader(stream)
            if row["endpoint"] == "pairs"
        ]
    rows = json.loads((DATA / "exact.json").read_text(encoding="utf-8"))["participants"]
    result = summarize_overlap(load(), entries, rows)
    assert result["Outside"]["original"] == (14, 20, 6)
    assert result["Outside"]["separate"] == (9, 10, 3)
    assert result["Inside"]["original"] == (33, 43, 7)
    assert result["Inside"]["separate"] == (19, 27, 4)
    for label, expected in (("Outside", (0.016214, 0.024444)), ("Inside", (0.030856, 0.129667))):
        assert (result[label]["shuffle"], result[label]["shift"]) == pytest.approx(
            expected, abs=5e-7
        )


def test_gallery_shows_every_pair_and_marks_equal_ratings():
    html = (ROOT / "Explore-pairs.html").read_text(encoding="utf-8")
    assert html.count("<details>") == 37
    assert html.count('class="yes">Matched</strong>') == 28
    assert html.count('class="no">Missed</strong>') == 9
    assert html.count('<th scope="row">') == 370
    assert "<script" not in html.lower()
    assert describe(-0.5, -1) == ("Less", "Agrees", "yes")
    assert describe(-0.5, 1) == ("Less", "Disagrees", "no")
    assert describe(0.5, 0) == ("More", "Equal ratings", "")


def test_bad_checksum_fails():
    with tempfile.TemporaryDirectory() as scratch:
        folder = Path(scratch)
        (folder / "sample").write_text("changed")
        (folder / "SHA256SUMS.txt").write_text("0" * 64 + "  sample\n")
        with pytest.raises(ValueError, match="differs"):
            verify(folder)


def test_history_and_coverage():
    ds = load()
    pairs, nights = tasks(ds)
    assert (len(pairs), len(nights)) == (63, 61)
    covered = [r for r in pairs if len(r[2]) >= 3]
    assert len(covered) == 37
    assert len({p for p, _, _ in covered}) == 7
    assert len({q for _, queries, _ in covered for q in queries}) == 38
    assert sum(len(h) >= 3 for _, _, h in nights) == 48
    for p, query, h in pairs + nights:
        assert set(h).isdisjoint(query)
        assert np.all(ds.person[list(h)] == p)
        assert max(ds.order[list(h)]) < min(ds.order[list(query)])


def test_query_answer_and_other_recording_are_unavailable():
    ds = load()
    bank, heads = load_features(ds)
    f = filters()
    pairs, _ = tasks(ds)
    _, queries, h = next(r for r in pairs if len(r[2]) >= 3)
    for q in queries:
        rows = [*h, q]
        expected = direct(
            bank[rows], heads[rows], ds.views, ds.order[rows], ds.stage[rows], ds.coords[list(h)], f
        )
        actual = masked_read(ds, bank, heads, q, h, f)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-9)
        with pytest.raises(ValueError):
            read(ds, bank, heads, np.arange(len(bank))[None], q, h + (q,), f)


def test_every_report_assignment_survives_removal_of_annotations():
    ds = load()
    bank, heads = load_features(ds)
    blank = replace(
        ds,
        ratings=np.zeros_like(ds.ratings),
        rating_sd=np.ones_like(ds.rating_sd),
        text_map=np.zeros_like(ds.text_map),
    )
    pairs, nights = tasks(blank)
    original = reference(blank, pairs, nights)
    readings, _ = predict(blank, bank, heads, np.arange(len(bank))[None], pairs, nights)
    _, sheet = collect(blank, original, readings, pairs, nights)
    with (DATA / "cases.csv").open(encoding="utf-8", newline="") as stream:
        expected = [row for row in csv.reader(stream) if row[0] == "pairs"]
    assert [list(map(str, row)) for row in sheet if row[0] == "pairs"] == expected


def test_exact_counts_share_nights():
    dist = combine([[1, 0, 0, 0, 1], [1, 0, 1]], 4)
    assert dist["assignments"] == 4
    assert dist["tail"] == 2
    assert dist["p"] == 0.5
    assert dist["mean"] == 1.5


def test_exact_distributions_and_corruption():
    ds = load()
    pairs = [r for r in tasks(ds)[0] if len(r[2]) >= 3]
    target = json.loads((DATA / "exact.json").read_text())
    rows = target["participants"]
    credits = {v["participant"]: v["half_points"] for v in rows}
    assert sum(credits.values()) == 56
    verify_histograms(ds, pairs, credits, rows, target)
    rows[0]["shift"][0] += 1
    with pytest.raises(ValueError):
        verify_histograms(ds, pairs, credits, rows, target)


def test_home_only_details_and_assignments():
    r = home()
    assert r["observed"] == 26 and r["fixed_outdoors"] == 27
    assert r["diagnostic"]["inaccessible"] == 14
    assert r["diagnostic"]["opportunities"] == 22
    assert r["control_counts"] == [82, 64, 63]
    np.testing.assert_allclose(r["controls"], [0.83, 0.65, 0.64], rtol=0, atol=1e-12)
    with pytest.raises(ValueError, match="control_counts"):
        check_home({**r, "control_counts": [81, 64, 63]}, r)


def test_detail_ties_use_the_same_field_order_on_every_draw():
    rows = np.array(
        [
            [0.5, np.nextafter(0.5, 1), 0, 0, 0, 0],
            [0, 0, 0.5, 0, 2, 0.5 + 5e-11],
            [0, 0, 0.5, 0, 2, 0.5 + 2e-10],
        ]
    )
    np.testing.assert_array_equal(pick(rows), [0, 2, 5])
    np.testing.assert_array_equal(pick(np.stack([rows, rows])), [[0, 2, 5]] * 2)
    rows[0, 0] = np.nan
    with pytest.raises(ValueError, match="Nonfinite"):
        pick(rows)


def test_detail_prior_ignores_unavailable_reports():
    ratings = np.full((5, 6), np.nan)
    ratings[0] = 0
    ratings[1] = 3
    cases = Cases(
        owner=np.array([0, 0, 0, 0, 1]),
        order=np.array([1, 2, 3, 4, 1]),
        stage=np.repeat("N2", 5),
        ratings=ratings,
        q=np.array([2]),
    )
    _, prior = inputs(cases)
    np.testing.assert_array_equal(prior, np.zeros((1, 6)))


def test_time_gap_blocks_an_event():
    x = np.zeros((8, 8))
    x[4, :] = np.nan
    small, large = mass(x)
    assert small == 0.0 and np.isnan(large)


def test_positive_weight_must_beat_all_competitors_at_once():
    prior = np.array([[3.0, 1.0, 0.0], [3.0, 2.0, 0.0]])
    delta = np.array([[0.0, 1.0, 2.0], [0.0, 1.0, 2.0]])
    np.testing.assert_array_equal(
        reachable(prior, delta), [[True, False, True], [True, True, True]]
    )


def test_artificial_event_mechanism():
    r = simulation(False, True)
    assert r["observed"] == 60 and r["scrambled_median"] == 38
