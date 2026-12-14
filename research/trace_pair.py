"""Inspect the diary weights and scene predictions for a pair in the study viewer."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "release"))

from dreamsystem import load
from dreamsystem.reading import Person
from morning.analysis import tasks
from morning.reader import filters, personal_reader
from morning.replay import load_features


def predict_pair(ds, pair, *, separate=None):
    """Compute signed weights before reading any report. Use only calibration coordinates."""
    person, query, history = pair
    support = np.array(history)
    if len(history) < 2 or np.any(ds.order[support] >= min(ds.order[list(query)])):
        raise ValueError("Calibration must precede both nights")
    if np.any(ds.person[[*history, *query]] != person):
        raise ValueError("Recordings must belong to the same sleeper")

    if separate is None:
        # The benchmark centres and adjusts the entire EEG series before reading a pair.
        rows = ds.rows(person)
        residual = ds.operator[rows] @ ds.x
        model = Person(residual, ds.views, ds.order[rows], ds.stage[rows])
        local = {row: i for i, row in enumerate(rows)}
        weights = model.weights([local[q] for q in query], [local[r] for r in history])
    else:
        if len(history) < 3:
            raise ValueError("Separate readings need at least three earlier entries")
        bank, heads = separate
        f = filters()
        weights = []
        for q in query:
            rows = [*history, q]
            model = personal_reader(
                bank[rows], heads[rows], ds.views, ds.order[rows], ds.stage[rows], f
            )
            weights.append(model.weights([len(history)], np.arange(len(history)))[0])
        weights = np.stack(weights)

    coords = ds.coords[support]
    predictions = weights @ (coords - coords.mean(axis=0))
    return weights, predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pair", type=int, help="Pair number in the online study, starting at 1")
    parser.add_argument("--method", choices=("original", "separate"), default="separate")
    args = parser.parse_args()
    ds = load()
    pairs, _ = tasks(ds)
    if not 1 <= args.pair <= len(pairs):
        parser.error(f"Pair numbers range from 1 to {len(pairs)}")
    pair = pairs[args.pair - 1]
    person, (a, b), history = pair
    if args.method == "separate" and len(history) < 3:
        parser.error(
            "This pair has too little history for separate readings. Use --method original."
        )
    bank = load_features(ds) if args.method == "separate" else None
    weights, predictions = predict_pair(ds, pair, separate=bank)

    left, right = ds.order[[a, b]].astype(int)
    print(f"Pair {args.pair} | sleeper {person + 1} | {args.method} | {ds.stage[a]}")
    print(f"Earlier night    Weight for night {left}    Weight for night {right}")
    for row, (x, y) in zip(history, weights.T, strict=True):
        print(f"{ds.order[row]:13.0f}    {x:+18.6f}    {y:+18.6f}")
    print("Predicted changes from the earlier diary mean")
    for night, (x, y) in zip((left, right), predictions, strict=True):
        print(f"  Night {night}: ({x:+.7f}, {y:+.7f})")

    # Only the scoring step can use the two withheld reports.
    report_delta = ds.coords[a] - ds.coords[b]
    margin = (predictions[0] - predictions[1]) @ report_delta
    outcome = "Tie" if abs(margin) < 1e-12 else "Matched" if margin > 0 else "Swapped"
    print(f"Withheld report difference: ({report_delta[0]:+.7f}, {report_delta[1]:+.7f})")
    print(f"Dot product: {margin:+.7g} | {outcome}")


if __name__ == "__main__":
    main()
