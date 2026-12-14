"""Reproduce every number of the release from the shipped inputs.

    python reproduce.py                 observed scores, checked against expected.json, plus 200 + 200 reassignment controls
    python reproduce.py --controls 0    observed scores only (a few seconds)
    python reproduce.py --controls 1000 more control draws (about 30 minutes)

Exit status 0 means every observed score equals the recorded one (the calibration curve is checked with the default
seed). Control p values are regenerated here with this package's own random draws and without the
selection corrections of the reviews (maximum over ensembles or over dimension subsets); the technical note gives those."""
import argparse
import json
import sys
import time
from pathlib import Path

import dreamsystem as D

HERE = Path(__file__).resolve().parent
LABEL = {
    "pair_matching": "Which of two nights a dream report belongs to",
    "pair_profile_seen": "How two dreams differed in what was seen (6 dimensions)",
    "pair_profile_ten": "How two dreams differed, all ten rated dimensions",
    "single_night": "One night: direction of its departure from the diary average",
    "single_night_full_report": "One night, whole-report target",
}
COND = {"earlier_reports_only": "earlier reports only", "all_other_reports": "all other reports"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--controls", type=int, default=200, help="number of shuffles and of order shifts (default 200; 0 = none)")
    ap.add_argument("--seed", type=int, default=20261116)
    ap.add_argument("--out", default=str(HERE / "reproduced.json"))
    args = ap.parse_args(argv)
    t0 = time.time()
    ds = D.load()
    expected = json.loads((HERE / "expected.json").read_text())
    observed = D.score(ds)
    print(f"Dream System release {D.__version__} | {ds.n_people} people, {len(ds.x)} home-headband recordings, {len(ds.pair_a)} pairs of nights")
    failures = []
    for name, want in expected["score"].items():
        got = observed[name]
        if abs(got["correct"] - want["correct"]) > 1e-9 or got["n"] != want["n"]:
            failures.append(f"{name}: got {got['correct']}/{got['n']}, recorded {want['correct']}/{want['n']}")
    for name, want in expected["by_people"].items():
        if abs(observed[name]["by_people"] - want) > 5e-4:
            failures.append(f"{name} by people: got {observed[name]['by_people']:.4f}, recorded {want}")
    statements = D.statement_test(ds)
    for cond, want in expected["statement_test"].items():
        if any(statements[cond][k] != v for k, v in want.items()):
            failures.append(f"statement test / {cond}: got {statements[cond]}, recorded {want}")
    ctrl = D.controls(ds, args.controls, args.seed, progress=50) if args.controls else {}
    print()
    print(f"{'endpoint':62s} {'calibration':22s} {'observed':>18s}   {'by people':>9s}   controls (shuffle | order shift)")
    rows = {}
    for key in LABEL:
        for cond in ("earlier_reports_only", "all_other_reports"):
            name = f"{key}/{cond}"
            o = observed[name]
            line = f"{LABEL[key]:62s} {COND[cond]:22s} {o['correct']:5.1f} / {o['n']:3d} = {o['score']:.3f}   {o['by_people']:9.3f}"
            rows[name] = dict(o)
            for kind in ctrl:
                c = ctrl[kind][name]
                p = D.p_value(o["score"], c)
                rows[name][kind] = dict(mean=float(c.mean()), sd=float(c.std()), p=p)
                line += f"   {c.mean():.3f} +- {c.std():.3f}, p {p:.3f}"
            print(line)
    curve = D.calibration_curve(ds, seed=args.seed)
    if args.seed == 20261116:
        for k, want in expected["calibration_curve"].items():
            if abs(curve[int(k)]["score"] - want) > 5e-5:
                failures.append(f"calibration curve, {k} reports: got {curve[int(k)]['score']:.4f}, recorded {want}")
    print()
    print("Pair matching against the number of known reports (five people with eight or more nights, the same 92 pairs):")
    print("   " + "   ".join(f"{k} reports: {v['score']:.3f}" for k, v in curve.items()))
    print()
    print("Description-level test - not achieved yet (what was seen; one statement per dimension and night):")
    for cond, s in statements.items():
        print(f"   {COND[cond]:22s} diary alone right {s['diary_alone']:.3f} | diary + EEG right {s['diary_plus_eeg']:.3f} | of the statements the EEG changed, {s['became_right']} became right and {s['became_wrong']} became wrong")
    Path(args.out).write_text(json.dumps(dict(version=D.__version__, controls=args.controls, seed=args.seed, endpoints=rows, calibration_curve={str(k): v for k, v in curve.items()}, statement_test=statements), indent=1))
    print()
    if failures:
        print("MISMATCH with the recorded values:")
        for f in failures:
            print("   " + f)
        return 1
    print(f"All observed scores equal the recorded values. Written {Path(args.out).name} | seconds {time.time() - t0:.0f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
