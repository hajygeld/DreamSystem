"""Exact within-sleeper null distributions, in half-credit units."""

from __future__ import annotations

import math
from itertools import permutations, product

import numpy as np

from .analysis import hit, read
from .reader import filters


def enumeration(ds, person, method):
    who = ds.rows(person)
    groups = []
    for cell in np.unique(ds.cell[who]):
        r = who[ds.cell[who] == cell]
        groups.append(r[np.argsort(ds.order_key[r], kind="stable")])
    if method == "shuffle":
        options = [list(permutations(g)) for g in groups]
    elif method == "shift":
        options = [[np.roll(g, i) for i in range(len(g))] for g in groups]
    else:
        raise ValueError("bad reassignment")
    count = math.prod(map(len, options))
    moves = np.tile(np.arange(len(ds.person)), (count, 1))
    dest = np.concatenate(groups)
    moves[:, dest] = np.array([np.concatenate(xs) for xs in product(*options)])
    np.testing.assert_array_equal(moves[0], np.arange(len(ds.person)))
    np.testing.assert_array_equal(
        np.sort(moves[:, who], axis=1), np.broadcast_to(np.sort(who), (count, len(who)))
    )
    np.testing.assert_array_equal(
        ds.cell[moves[:, who]], np.broadcast_to(ds.cell[who], (count, len(who)))
    )
    if len(np.unique(moves[:, who], axis=0)) != count:
        raise ValueError("duplicate reassignment")
    return moves


def combine(histograms, half_points):
    # Python integers preserve exact multiplicities across sleepers.
    dist = np.array([1], dtype=object)
    for counts in histograms:
        dist = np.convolve(dist, np.array(counts, dtype=object))
    total = sum(dist)
    tail = sum(dist[half_points:])
    return {
        "assignments": int(total),
        "tail": int(tail),
        "p": float(tail / total),
        "mean": float(sum(i * n for i, n in enumerate(dist)) / (2 * total)),
        "half_credit_histogram": list(map(int, dist)),
    }


def recount(ds, bank, heads, pairs, forecasts):
    """Recompute all admissible assignments, preserving shared nights within each sleeper."""
    f = filters()
    per_person = []
    for p in sorted({row[0] for row in pairs}):
        group = [(qs, h) for who, qs, h in pairs if who == p]
        rows = ds.rows(p)
        all_moves = enumeration(ds, p, "shuffle")
        shifts = enumeration(ds, p, "shift")
        index = {tuple(m): i for i, m in enumerate(all_moves[:, rows])}
        shift_ix = np.array([index[tuple(m)] for m in shifts[:, rows]])
        print("Person", p, "pairs", len(group), "permutations", len(all_moves), flush=True)
        preds = {}
        for j, (q, h) in enumerate(sorted({(q, h) for qs, h in group for q in qs})):
            val = read(ds, bank, heads, all_moves, q, h, f)
            np.testing.assert_allclose(val[0], forecasts[q, h][0], rtol=0, atol=1e-9)
            preds[q, h] = val
            if len(all_moves) > 10000:
                print("  reading", j + 1, flush=True)
        score = np.zeros(len(all_moves), dtype=int)
        for (a, b), h in group:
            score += (2 * hit((preds[a, h] - preds[b, h]) @ (ds.coords[a] - ds.coords[b]))).astype(
                int
            )
        per_person.append(
            {
                "participant": int(p),
                "pairs": len(group),
                "half_points": int(score[0]),
                "shuffle": np.bincount(score, minlength=2 * len(group) + 1).tolist(),
                "shift": np.bincount(score[shift_ix], minlength=2 * len(group) + 1).tolist(),
            }
        )

    return per_person
