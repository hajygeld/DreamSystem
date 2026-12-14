"""Define the eligible comparisons and score the fixed morning replay."""

from __future__ import annotations

import numpy as np
from dreamsystem import SEEN, p_value, reassignment
from dreamsystem.core import ensemble_weights
from dreamsystem.evaluate import person_kernels

from .reader import direct, directions, filters

N = 199


def assignments(ds):
    moves = [np.arange(len(ds.order))]
    for k, method in enumerate(("shuffle", "shift")):
        rng = np.random.default_rng([7513, k])
        moves.extend(reassignment(ds, method, rng) for _ in range(N))
    moves = np.stack(moves)
    np.testing.assert_array_equal(ds.cell[moves], np.broadcast_to(ds.cell, moves.shape))
    return moves


def tasks(ds):
    pairs = []
    nights = []
    for p in range(ds.n_people):
        rows = ds.rows(p)
        rows = rows[np.argsort(ds.order[rows])]
        if len(set(ds.order[rows])) != len(rows):
            raise ValueError("tied nights")
        for i, q in enumerate(rows[2:], 2):
            nights.append((p, (q,), tuple(rows[:i])))
        for a, b in zip(ds.pair_a, ds.pair_b, strict=True):
            if ds.person[a] != p:
                continue
            if ds.cell[a] != ds.cell[b] or ds.stage[a] != ds.stage[b]:
                raise ValueError("ineligible pair")
            h = rows[ds.order[rows] < min(ds.order[a], ds.order[b])]
            if len(h) >= 2:
                pairs.append((p, (a, b), tuple(h)))
    return pairs, nights


def reference(ds, pairs, nights):
    residual = ds.operator @ ds.x
    results = {}
    for p in range(ds.n_people):
        rows = ds.rows(p)
        kernels = person_kernels(ds, residual, rows)
        local = {r: k for k, r in enumerate(rows)}
        for who, query, h in pairs + nights:
            if who != p:
                continue
            support = np.array(h)
            w = ensemble_weights(
                kernels,
                ds.state[[query[0]]],
                np.array([[local[r] for r in support]]),
                np.array([[local[r] for r in query]]),
            )[0]
            coords = ds.coords[support]
            results[query] = w @ (coords - coords.mean(0))
    return results


def read(ds, bank, heads, moves, q, h, f, check=False):
    rows = np.array([*h, q])
    if not (len(set(rows)) == len(rows) and np.all(ds.person[rows] == ds.person[q])):
        raise ValueError("invalid history")
    order, stage = ds.order[rows], ds.stage[rows]
    coords = ds.coords[rows[:-1]]
    # Inputs are independent EDF features. Each permutation needs only its distinct local lists.
    sequence, inv = np.unique(moves[:, rows], axis=0, return_inverse=True)
    values = []
    for start in range(0, len(sequence), 48):
        ix = sequence[start : start + 48]
        values.append(directions(bank[ix], heads[ix], ds.views, order, stage, coords, f))
    out = np.concatenate(values)[inv.reshape(-1)]
    if not np.isfinite(out).all():
        raise ValueError("invalid forecast")
    if check:
        error = 0.0
        for m in (0, 1, N + 1) if len(moves) > N + 1 else (0,):
            ix = moves[m, rows]
            other = direct(bank[ix], heads[ix], ds.views, order, stage, coords, f)
            error = max(error, float(np.max(np.abs(other - out[m]))))
        if error > 1e-8:
            raise ValueError(f"frozen reader disagreement {q} {len(h)} {error:g}")
        return out, error
    return out


def predict(ds, bank, heads, moves, pairs, nights):
    keys = sorted({(q, h) for _, query, h in pairs + nights if len(h) >= 3 for q in query})
    f = filters()
    forecasts = {}
    maximum = 0.0
    for i, (q, h) in enumerate(keys, 1):
        outputs, error = read(ds, bank, heads, moves, q, h, f, True)
        forecasts[q, h] = outputs
        maximum = max(maximum, error)
        if i % 10 == 0:
            print(i, "/", len(keys), "prefix forecasts", flush=True)
    return forecasts, maximum


def hit(x):
    return np.where(abs(x) < 1e-12, 0.5, (x > 0).astype(float))


def collect(ds, ref, forecasts, pairs, nights):
    groups = {}
    sheet = []
    draws = len(next(iter(forecasts.values())))
    for p, query, h in pairs + nights:
        full = ref[query]
        covered = len(h) >= 3
        readings = (
            np.stack([forecasts[q, h] for q in query], axis=1)
            if covered
            else np.zeros((draws, len(query), 2))
        )
        both = np.concatenate((full[None], readings), axis=0)
        if len(query) == 2:
            a, b = query
            delta = both[:, 0] - both[:, 1]
            scores = {"pairs": hit(delta @ (ds.coords[a] - ds.coords[b]))}
            rated = (ds.ratings[a].astype(float) - ds.ratings[b]) / ds.rating_sd[p]
            profile = delta @ ds.text_map[p]
            for label, fields in (("ten", np.arange(10)), ("six", list(SEEN))):
                if np.any(abs(rated[fields]) > 1e-12):
                    scores[label] = hit(profile[:, fields] @ rated[fields])
        else:
            (a,) = query
            b = -1
            scores = {"singles": hit(both[:, 0] @ (ds.coords[a] - ds.coords[list(h)].mean(0)))}
        for metric, values in scores.items():
            groups.setdefault(metric, []).append((p, covered, values))
            sheet.append(
                [metric, p, a, b, len(h), int(covered), values[0], values[1] if covered else ""]
            )
    return groups, sheet


def summarize(entries):
    who = np.array([e[0] for e in entries])
    use = np.array([e[1] for e in entries])
    scores = np.stack([e[2] for e in entries])
    totals = scores[use].sum(0)
    hits = scores[:, 1]
    persons = np.unique(who[use])
    per_person = [float(hits[use & (who == p)].mean()) for p in persons]
    drop = [float(hits[use & (who != p)].mean()) for p in persons]

    def control(x):
        return {"mean_count": float(x.mean()), "p": p_value(totals[1], x)}

    result = {
        "total": len(who),
        "frozen_all": float(scores[:, 0].sum()),
        "covered": int(use.sum()),
        "people": len(persons),
        "frozen_same": float(totals[0]),
        "independent": float(totals[1]),
        "half_for_unavailable": float(hits.sum()),
        "per_person_mean": float(np.mean(per_person)),
        "leave_one_out": [min(drop), max(drop)],
    }
    if len(totals) == 2 * N + 2:
        result.update(shuffle=control(totals[2 : 2 + N]), shift=control(totals[2 + N :]))
    elif len(totals) != 2:
        raise ValueError("Incomplete control stream")
    return result
