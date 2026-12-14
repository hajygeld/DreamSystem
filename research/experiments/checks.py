"""Recording sensitivity and aggregate checks for the accompanying technical note."""

from __future__ import annotations

import json
from dataclasses import replace
from functools import lru_cache
from math import comb
from pathlib import Path

import numpy as np
from dreamsystem import CONDITIONS, load, score

DATA = Path(__file__).resolve().parent / "data"

# Credits with all other reports and earlier reports only, in that order.
CREDITS = {
    "full": {
        "AS-IS": (100.5, 47),
        "LAST 30 s": (83, 42.5),
        "LAST 59 s": (86.5, 43),
        "EARLIER 59 s": (95, 42.5),
        "BAND": (83, 37.5),
        "LOW-PASS 25 Hz": (90, 38),
        "LOW-PASS 35 Hz": (96, 46),
        "HIGH-PASS 1 Hz": (87, 37.5),
        "ONLY 25-45 Hz": (76, 36),
        "ONLY 12-25 Hz": (75, 34),
        "ONLY BELOW 12 Hz": (85, 32.5),
    },
    "frontal": {
        "frontal_reference": (86.5, 40),
        "FRONTAL": (70, 28),
        "BAND+FRONTAL": (64.5, 25.5),
    },
    "posterior": {
        "posterior_reference": (84, 40),
        "POSTERIOR-INCLUDING ONLY": (76, 28),
    },
}
DENOMINATORS = {"full": (140, 63), "frontal": (121, 54), "posterior": (118, 53)}


def subset(ds, rows, operator):
    """Preserve the frozen pair list, then remap its endpoints to the available rows."""
    if (
        rows.ndim != 1
        or rows.dtype.kind not in "iu"
        or len(rows) == 0
        or np.any(rows < 0)
        or np.any(rows >= len(ds.x))
        or np.any(np.diff(rows.astype(int)) <= 0)
    ):
        raise ValueError("Expected unique ordered row numbers")
    owners, person, counts = np.unique(ds.person[rows], return_inverse=True, return_counts=True)
    if (
        counts.min() < 4
        or operator.shape != (len(rows), len(rows))
        or not np.isfinite(operator).all()
    ):
        raise ValueError("Invalid cohort")
    remap = np.full(len(ds.x), -1)
    remap[rows] = np.arange(len(rows))
    a, b = remap[ds.pair_a], remap[ds.pair_b]
    keep = (a >= 0) & (b >= 0)
    fields = [
        "x",
        "sample_id",
        "coords",
        "embedding",
        "ratings",
        "cell",
        "state",
        "stage",
        "order",
        "order_key",
    ]
    return replace(
        ds,
        person_id=ds.person_id[owners],
        person=person,
        operator=operator,
        pair_a=a[keep],
        pair_b=b[keep],
        text_map=ds.text_map[owners],
        rating_sd=ds.rating_sd[owners],
        **{field: getattr(ds, field)[rows] for field in fields},
    )


def recordings():
    ds = load()
    print("\nRecording conditions                All other reports    Earlier only")
    with np.load(DATA / "recordings.npz", allow_pickle=False) as z:
        np.testing.assert_array_equal(z["full_rows"], np.arange(len(ds.x)))
        np.testing.assert_allclose(z["full_operator"], ds.operator, atol=1e-13, rtol=0)
        for cohort, variants in CREDITS.items():
            part = subset(ds, z[cohort + "_rows"], z[cohort + "_operator"])
            for name, expected in variants.items():
                x = z[name]
                if x.shape != part.x.shape or not np.isfinite(x).all():
                    raise ValueError("Invalid feature matrix")
                results = score(replace(part, x=x))
                values = [results["pair_matching/" + key] for key in CONDITIONS]
                totals = tuple(row["n"] for row in values)
                earned = tuple(row["correct"] for row in values)
                if totals != DENOMINATORS[cohort] or earned != expected:
                    raise ValueError(f"Unexpected result for {name}: {earned} on {totals}")
                counts = [f"{a:g}/{n}" for a, n in zip(earned, totals, strict=True)]
                print(f"  {name:<32} {counts[0]:>12} {counts[1]:>19}")


@lru_cache(None)
def interleave(low, high):
    """Counts by number of concordances when inserting a tied group of higher targets."""
    if low == 0 or high == 0:
        return (1,)
    # Ending with a lower target adds no concordances. Ending with a higher
    # target places it after every remaining lower one, adding 'low'.
    bins = [0] * (low * high + 1)
    for i, n in enumerate(interleave(low - 1, high)):
        bins[i] += n
    for i, n in enumerate(interleave(low, high - 1)):
        bins[i + low] += n
    return tuple(bins)


def exact_concordance(labs):
    """Condition on distinct model scores and permute targets within each sleeper and stage."""
    distribution = np.array([1], dtype=object)
    count = denominator = 0
    permutations = 1
    for lab in labs.values():
        pairs = 0
        for pattern, frequency in lab["tie_sizes"]:
            if len(pattern) < 2 or min(pattern) < 1 or frequency < 1:
                raise ValueError("Invalid tie sizes")
            lower = 0
            for size in pattern:
                pairs += lower * size * frequency
                permutations *= comb(lower + size, size) ** frequency
                if lower:
                    ways = np.array(interleave(lower, size), dtype=object)
                    for _ in range(frequency):
                        distribution = np.convolve(distribution, ways)
                lower += size
        if pairs != lab["pairs"] or not 0 <= lab["concordant"] <= pairs:
            raise ValueError("Inconsistent concordance counts")
        count += lab["concordant"]
        denominator += pairs
    if len(distribution) != denominator + 1 or sum(distribution) != permutations:
        raise ValueError("Invalid null distribution")
    return count, denominator, sum(distribution[count:]) / permutations


def aggregate():
    print("\nAggregate checks. No individual records from the external studies are loaded.")
    data = json.loads((DATA / "richness.json").read_text(encoding="utf8"))
    for name, expected in [("proxy", (295, 482)), ("elements", (159, 255))]:
        count, n, p = exact_concordance(data[name])
        if (count, n) != expected:
            raise ValueError("Richness totals changed")
        print(f"  Richness, {name}: {count}/{n} = {count / n:.4f}, exact one-sided p = {p:.7f}")
    data = json.loads((DATA / "external.json").read_text(encoding="utf8"))
    cap = data["cap"]
    count, n = map(sum, zip(*cap["by_stage"].values(), strict=True))
    if (count, n) != (747, 1246):
        raise ValueError("Cap totals changed")
    print(f"  101 Nights: {count}/{n} = {count / n:.4f}")
    for kind, label, expected in [
        ("S", "Within-stage shuffles", (11, 500)),
        ("G", "Whole-series shifts", (2, 71)),
    ]:
        bins = cap["null_half_points"][kind]
        tail = sum(f for v, f in bins if v >= 2 * count)
        draws = sum(f for _, f in bins)
        if (tail, draws) != expected:
            raise ValueError("Cap reassignment totals changed")
        print(
            f"    {label}: {tail}/{draws} reached the observed score, p = {(1 + tail) / (1 + draws):.5f}"
        )
    scan = data["scan"]
    if (scan["participants"], scan["correct"], scan["pairs"]) != (10, 19, 42):
        raise ValueError("SCAN summary changed")
    print(
        f"  SCAN: {scan['correct']}/{scan['pairs']} = {scan['correct'] / scan['pairs']:.4f} (summary only)"
    )


def run():
    recordings()
    aggregate()
