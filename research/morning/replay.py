"""Check observations from the independent EEG features and exact null counts."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import replace

import numpy as np
from dreamsystem import load

from . import DATA, ROOT
from .analysis import assignments, collect, predict, read, reference, summarize, tasks
from .controls import combine, recount
from .gallery import render
from .overlap import summarize_overlap
from .reader import filters


def load_features(ds):
    with np.load(DATA / "bank.npz", allow_pickle=False) as z:
        np.testing.assert_array_equal(ds.sample_id, z["ids"])
        bank, heads = z["single"], z["heads"].astype(float)
    if bank.shape != ds.x.shape or heads.shape != (len(bank), 5, 768):
        raise ValueError("Unexpected feature shape")
    if not np.isfinite(bank).all() or not np.isfinite(heads).all():
        raise ValueError("Nonfinite decoder features")
    return bank, heads


def masked_read(ds, bank, heads, q, h, f):
    """Replace every unpermitted input with a sentinel, including other people's data."""
    rows = [*h, q]
    if np.any(ds.order[list(h)] >= ds.order[q]) or np.any(ds.person[list(h)] != ds.person[q]):
        raise ValueError("invalid prefix")
    x = np.full_like(bank, np.nan)
    x[rows] = bank[rows]
    z = np.full_like(heads, np.nan)
    z[rows] = heads[rows]
    y = np.full_like(ds.coords, np.nan)
    y[list(h)] = ds.coords[list(h)]
    order = np.full_like(ds.order, np.nan, dtype=float)
    order[rows] = ds.order[rows]
    stage = np.full_like(ds.stage, "?")
    stage[rows] = ds.stage[rows]
    masked = replace(
        ds,
        coords=y,
        order=order,
        stage=stage,
        x=np.full_like(ds.x, np.nan),
        operator=np.full_like(ds.operator, np.nan),
        ratings=np.full_like(ds.ratings, 0),
    )
    return read(masked, x, z, np.arange(len(bank))[None, :], q, h, f)[0]


def verify_histograms(ds, pairs, credits, records, expected):
    """Recombine integer histograms after checking their sizes and observed counts."""
    people = sorted({p for p, _, _ in pairs})
    if people != [r["participant"] for r in records]:
        raise ValueError("Participant mismatch")
    for p, row in zip(people, records, strict=True):
        sizes = np.unique(ds.cell[ds.rows(p)], return_counts=True)[1]
        n = sum(who == p for who, _, _ in pairs)
        if (
            row["pairs"] != n
            or row["half_points"] != credits[p]
            or sum(row["shuffle"]) != math.prod(math.factorial(int(s)) for s in sizes)
            or sum(row["shift"]) != math.prod(map(int, sizes))
        ):
            raise ValueError(f"Unexpected assignment counts for participant {p}")
        for kind in ("shuffle", "shift"):
            if len(row[kind]) != 2 * n + 1 or min(row[kind]) < 0:
                raise ValueError("Invalid half-credit histogram")
    for kind in ("shuffle", "shift"):
        dist = combine([r[kind] for r in records], sum(credits.values()))
        if dist != expected[kind]:
            raise ValueError(f"Exact {kind} distribution disagrees")
        print(f"  {kind:7s}  mean {dist['mean'] / len(pairs):.1%}  exact p = {dist['p']:.5f}")


def compare_results(groups, sampled):
    expected = json.loads((DATA / "scores.json").read_text(encoding="utf-8"))
    if set(groups) != set(expected):
        raise ValueError("Endpoint mismatch")
    for name, entries in groups.items():
        got = summarize(entries)
        want = expected[name].copy()
        if not sampled:
            del want["shuffle"], want["shift"]
        if set(got) != set(want):
            raise ValueError(f"Missing summary for {name}")
        for k, v in got.items():
            if k in ("shuffle", "shift"):
                np.testing.assert_allclose(
                    [v["p"], v["mean_count"]],
                    [want[k]["p"], want[k]["mean_count"]],
                    rtol=0,
                    atol=1e-10,
                )
            else:
                np.testing.assert_allclose(v, want[k], rtol=0, atol=1e-10, err_msg=f"{name}/{k}")
    return expected


def run(*, sampled=False, exact=False, raw=None):
    ds = load()
    bank, heads = load_features(ds)
    if raw:
        from .raw import rebuild

        bank, heads = rebuild(ds, raw, bank, heads)
    pairs, nights = tasks(ds)
    ref = reference(ds, pairs, nights)
    moves = assignments(ds) if sampled else np.arange(len(bank))[None, :]
    forecasts, maximum = predict(ds, bank, heads, moves, pairs, nights)
    f = filters()
    for (q, h), y in forecasts.items():
        masked = masked_read(ds, bank, heads, q, h, f)
        np.testing.assert_allclose(masked, y[0], atol=1e-9, rtol=0)
    print(
        f"Checked {len(forecasts)} masked readings against the release reader. Maximum direct error {maximum:.2g}."
    )
    groups, sheet = collect(ds, ref, forecasts, pairs, nights)
    with (DATA / "cases.csv").open(newline="", encoding="utf-8") as stream:
        stored = list(csv.reader(stream))[1:]
    if stored != [list(map(str, row)) for row in sheet]:
        raise ValueError("Case sheet disagreement")
    scores = compare_results(groups, sampled)
    for name, label in (
        ("pairs", "Report assignment"),
        ("singles", "Single-night direction"),
        ("six", "Six-field profile"),
        ("ten", "Ten-field profile"),
    ):
        s = scores[name]
        print(
            f"{label:24s} {s['independent']:g}/{s['covered']}   original on same cases {s['frozen_same']:g}/{s['covered']}"
        )
    if sampled:
        print("Recomputed both sampled controls (199 each).")
    eligible = [r for r in pairs if len(r[2]) >= 3]
    readings = {(q, len(h)): y[0] for (q, h), y in forecasts.items()}
    if render(ds, eligible, readings) != (ROOT / "Explore-pairs.html").read_text(encoding="utf-8"):
        raise ValueError("Pair viewer disagrees with recomputed predictions")
    print("Verified all 37 comparisons and 370 detail rows in the offline viewer.")
    credits = {}
    for p, covered, values in groups["pairs"]:
        if covered:
            credits[p] = credits.get(p, 0) + int(2 * values[1])
    expected = json.loads((DATA / "exact.json").read_text(encoding="utf-8"))
    if expected["half_points"] != sum(credits.values()):
        raise ValueError("Wrong observed count")
    records = expected["participants"]
    if exact:
        recomputed = recount(ds, bank, heads, eligible, forecasts)
        if recomputed != records:
            raise ValueError("Enumerated control distributions changed")
        print("Re-enumerated every within-person assignment.")
    else:
        print(
            "Recomputed exact tails from supplied participant histograms. Use --exact to regenerate them."
        )
    verify_histograms(ds, eligible, credits, records, expected)
    print("The 37 covered pairs come from seven development participants. The two scores overlap.")
    print("\nReport adapter training pool (retrospective, same development cohort)")
    for label, result in summarize_overlap(ds, groups["pairs"], records).items():
        a, b, n = result["original"]
        c, d, m = result["separate"]
        print(f"  {label}: original {a:g}/{b} ({n} sleepers), separate {c:g}/{d} ({m} sleepers)")
        print(
            f"    Separate readings: shuffle p={result['shuffle']:.5f}, shift p={result['shift']:.5f}"
        )
