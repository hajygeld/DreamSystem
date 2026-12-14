"""Read one person's dreams from their own headband recordings and dream diary.

    python run_pipeline.py nights.csv --weights <decoder folder>

nights.csv has one row per awakening, with the columns
    edf            the recording (path relative to the table); it must END at the awakening
    night          night number, in recording order
    stage          sleep stage before the awakening: N1, N2, N3, REM (or W)
    report         the dream report, or a .txt file holding it; LEAVE EMPTY for a night you want read;
                   "none" for an awakening without a dream (used only for the person's typical amplitude, as in the
                   research pipeline, which took that amplitude over all of a person's awakenings)
    bad_channels   optional: 1-based positions of EEG channels to drop, e.g. "4 6"

At least four usable recordings are needed, and every night to be read needs at least two other nights with a report
(more is better: matching improves with the number of known reports). The output says, for every night without a
report, in which direction its dream departed from the person's other dreams, and how well the system does on this
person's own nights with reports (each one read as if its report were unknown). Written to reading.json as well.

The decoder features are cached next to the table (features.npz), keyed on the recordings' content, the settings and
the decoders' SHA-256, so a rerun with new or changed reports needs no GPU. Recordings are filtered and checked exactly
as in the research pipeline; the nuisance step is person centring only (the benchmark also removed time slopes fitted
on lab-mates; see PIPELINE.md)."""
import argparse
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

import dreamsystem as D
from dreamsystem.data import DIMENSION_NAMES, SEEN, content_map
from dreamsystem.reading import STATE, Person, profile, residualise

NOTE = ("What this is: a comparative reading. In the benchmark (13 people, home headband) the overall direction of a night's departure from the "
        "person's other dreams was right about two times in three, and which of two nights a report belongs to was right three times in four; "
        "single statements were right 55% of the time and, on their own, did not beat what the person's diary alone would suggest.")


def load_table(path):
    path = Path(path)
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    need = {"edf", "night", "stage", "report"}
    if not rows or need - set(rows[0]):
        raise SystemExit(f"{path.name}: needs the columns {sorted(need)} (bad_channels optional)")
    out = []
    for r in rows:
        report = (r.get("report") or "").strip()
        amplitude_only = report.lower() == "none"
        if amplitude_only:
            report = ""
        elif report.lower().endswith(".txt"):
            report = (path.parent / report).read_text(encoding="utf-8").strip()
        out.append(dict(edf=path.parent / r["edf"].strip(), night=float(r["night"]), stage=r["stage"].strip().upper(), report=report or None,
                        amplitude_only=amplitude_only, bad=[int(t) for t in (r.get("bad_channels") or "").replace(",", " ").split()]))
        if out[-1]["stage"] not in STATE:
            raise SystemExit(f"{path.name}: stage {r['stage']!r} of {r['edf']} is not one of {sorted(STATE)}")
    return out


def recordings(rows, line_freq, average_reference):
    from dreamsystem import pipeline as P
    segs, keep, notes = [], [], []
    for k, r in enumerate(rows):
        try:
            data, names, rate = P.read_edf(r["edf"])
            segs.append(P.absolute_segment(P.prepare_recording(data, names, rate, line_freq, r["bad"]), average_reference))
            keep.append(k)
        except P.RecordingExcluded as e:
            notes.append(f"{r['edf'].name}: not used ({e.reason})")
    return segs, keep, notes


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def cache_key(rows, args, weights):
    """Everything the decoder features depend on: each recording's content (in table order), its channel and amplitude
    settings, the processing settings and the decoders' SHA-256."""
    from dreamsystem import pipeline as P
    items = [[file_sha256(r["edf"]), r["bad"], r["amplitude_only"]] for r in rows]
    spec = dict(recordings=items, line_freq=args.line_freq, average_reference=args.average_reference, preprocessing=P.PREPROCESSING, artifacts=P.ARTIFACTS,
                decoders=weights, version=D.__version__)
    return hashlib.sha256(json.dumps(spec, sort_keys=True, default=str).encode()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("table")
    ap.add_argument("--weights", help="folder with run_e84/, run_e127/, run_e84s1/, run_e84s2/, run_e84s3/ (each holding best.pt); or set DREAMSYSTEM_WEIGHTS")
    ap.add_argument("--allow-other-weights", action="store_true", help="accept checkpoints other than the released ones (their SHA-256 enters the cache key)")
    ap.add_argument("--device", default="cuda", help="cuda (default) or cpu (slow)")
    ap.add_argument("--line-freq", type=float, default=50.0, help="mains frequency where the recording was made: 50 (default) or 60")
    ap.add_argument("--average-reference", action="store_true", help="subtract the mean over channels (scalp caps; not for headband derivations)")
    ap.add_argument("--condition", choices=("all", "earlier"), default="all", help="calibrate on all other reports (default) or on earlier nights only")
    ap.add_argument("--out", default=None, help="output JSON (default: reading.json next to the table)")
    args = ap.parse_args(argv)
    t0 = time.time()
    rows = load_table(args.table)
    table = Path(args.table)
    cache = table.parent / "features.npz"
    ds = D.load()
    from dreamsystem import pipeline as P
    have_weights = bool(args.weights or os.environ.get("DREAMSYSTEM_WEIGHTS"))
    if have_weights:
        P.configure(args.weights, allow_other_weights=args.allow_other_weights)
    key = cache_key(rows, args, P.weights_identity())
    notes = []
    cached = None
    if cache.exists():
        with np.load(cache) as z:
            if str(z["key"]) == key:
                cached = (z["x"], list(z["keep"]), list(z["notes"].astype(str)))
    if cached is not None:
        x, keep, notes = cached
        print(f"decoder features from {cache.name}")
    else:
        if not have_weights:
            raise SystemExit("no cached features for these recordings and settings: give --weights (or set DREAMSYSTEM_WEIGHTS)")
        segs, usable, notes = recordings(rows, args.line_freq, args.average_reference)
        use = [i for i, k in enumerate(usable) if not rows[k]["amplitude_only"]]
        keep = [usable[i] for i in use]
        print(f"{len(usable)} of {len(rows)} recordings usable, {len(keep)} with a dream report or to be read | seconds {time.time() - t0:.0f}", flush=True)
        if len(keep) < 4:
            raise SystemExit("fewer than four usable recordings with a report or to be read")
        ex = P.extract([(segs, use)], args.device, progress=lambda run: print(f"   decoder {run} done | seconds {time.time() - t0:.0f}", flush=True))[0]
        x = P.feature_bank(ex, ds.views, ds.x.shape[1])
        np.savez_compressed(cache, x=x, keep=np.array(keep), notes=np.array(notes, dtype=str), key=key)
    for n in notes:
        print("   " + n)
    used = [rows[k] for k in keep]
    order = np.array([r["night"] for r in used])
    stage = np.array([r["stage"] for r in used])
    known = np.array([r["report"] is not None for r in used])
    coords = np.full((len(used), 2), np.nan)
    if known.any():
        from dreamsystem.pipeline.text import ReportEncoder
        _, coords[known] = ReportEncoder("cpu").target([r["report"] for r in used if r["report"] is not None])
    person = Person(residualise(x), ds.views, order, stage)
    condition = "all_other_reports" if args.condition == "all" else "earlier_reports_only"
    tmap, dims = content_map()
    nights = []
    print()
    for q in np.flatnonzero(~known):
        direction, support = person.read_night(q, coords, known, condition)
        item = dict(edf=used[q]["edf"].name, night=used[q]["night"], stage=used[q]["stage"])
        if direction is None:
            item["reading"] = None
            print(f"Night {used[q]['night']:g} ({used[q]['stage']}): fewer than two other nights with a report, not read")
        else:
            prof = profile(direction, tmap)
            ranked = [int(k) for k in np.argsort(-np.abs(prof))]
            said = [("more " if prof[k] > 0 else "less ") + DIMENSION_NAMES[dims[k]] for k in ranked[:3]]
            item.update(calibration_nights=[used[s]["night"] for s in support], scene_direction=direction.tolist(),
                        content_profile={dims[k]: float(prof[k]) for k in range(len(dims))}, seen_dimensions=[dims[k] for k in SEEN], leading_statements=said)
            print(f"Night {used[q]['night']:g} ({used[q]['stage']}), read against the reports of {len(support)} other nights:")
            print("   compared with this person's other dreams: " + ", ".join(said))
        nights.append(item)
    check = person.self_check(coords, known, condition) if known.sum() >= 3 else dict(pairs=[], nights=[])
    pairs = [h for *_, h in check["pairs"]]
    singles = [h for _, h in check["nights"]]
    print()
    print("On this person's own nights with a report, each read as if its report were unknown:")
    if pairs:
        print(f"   which of two nights a report belongs to: {sum(pairs):g} of {len(pairs)} pairs ({np.mean(pairs):.0%})")
    if singles:
        print(f"   direction of a single night: {sum(singles):g} of {len(singles)} nights ({np.mean(singles):.0%})")
    if len(pairs) < 20:
        print("   (few nights: a rough estimate)")
    print()
    print(NOTE)
    out = Path(args.out) if args.out else table.parent / "reading.json"
    out.write_text(json.dumps(dict(version=D.__version__, condition=condition, recordings_used=len(used), notes=notes, nights=nights,
                                   self_check=dict(pairs=[dict(night_a=used[a]["night"], night_b=used[b]["night"], right=h) for a, b, h in check["pairs"]],
                                                   single_nights=[dict(night=used[q]["night"], right=h) for q, h in check["nights"]]),
                                   note=NOTE), indent=1))
    print(f"\nwritten {out.name} | seconds {time.time() - t0:.0f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
