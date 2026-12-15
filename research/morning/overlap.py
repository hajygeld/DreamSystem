"""Retrospective check of overlap with the report adapter's training pool."""

import csv

from . import DATA
from .controls import combine


def adapter_members(ds):
    """Use the same zero-based sleeper indices as the comparison sheet."""
    with (DATA / "adapter_split.csv").open(encoding="utf-8", newline="") as stream:
        records = list(csv.DictReader(stream))
    if len(records) != ds.n_people:
        raise ValueError("Incomplete adapter split")
    members = set()
    for p, row in enumerate(records):
        train = int(row["training_records"])
        test = int(row["held_out_records"])
        excluded = int(row["excluded_records"])
        if (
            int(row["participant"]) != p
            or min(train, test, excluded) < 0
            or (train > 0) == (test > 0)
            or train + test + excluded != len(ds.rows(p))
        ):
            raise ValueError(f"Invalid adapter split for participant {p}")
        if train:
            members.add(p)
    return members


def summarize_overlap(ds, entries, histograms):
    """Partition whole sleepers, retaining all pairs and their shared nights."""
    members = adapter_members(ds)
    results = {}
    for label, inside in (("Outside", False), ("Inside", True)):
        pairs = [row for row in entries if (row[0] in members) == inside]
        covered = [row for row in pairs if row[1]]
        people = {p for p, _, _ in covered}
        rows = [r for r in histograms if r["participant"] in people]
        points = sum(int(2 * scores[1]) for _, _, scores in covered)
        if (
            sum(r["pairs"] for r in rows) != len(covered)
            or sum(r["half_points"] for r in rows) != points
        ):
            raise ValueError("Adapter split disagrees with assignment histograms")
        results[label] = {
            "original": (sum(v[0] for _, _, v in pairs), len(pairs), len({p for p, _, _ in pairs})),
            "separate": (points / 2, len(covered), len(people)),
            "shuffle": combine([r["shuffle"] for r in rows], points)["p"],
            "shift": combine([r["shift"] for r in rows], points)["p"],
        }
    return results
