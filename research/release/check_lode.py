"""Rebuild the shipped feature bank from the public LODE recordings and check it (needs the raw-recording stage).

    python check_lode.py --lode <LODE folder> --weights <decoder folder>

<LODE folder> holds Records.csv and the unpacked Data.zip of DREAM set 3 (Data/PSG/<subject>/<file>.edf and Data/Reports/).
Every LODE recording goes through the same steps the research ingestion used (bad channels from Records.csv, the same
exclusions); each person's typical amplitude is taken over all of that person's usable recordings; the 87 benchmark
recordings are then read by the five decoders and turned into the fifteen views. The script reports how far the rebuilt
bank is from data/headband_v1.npz and scores the endpoints on the rebuilt bank; it exits with status 1 unless every view
is within FEATURE_TOLERANCE of the shipped bank and every endpoint count is identical. Report text is only checked for presence
(the research ingestion excluded dream recordings without a report); it is never read."""
import argparse
import dataclasses
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

import dreamsystem as D

HERE = Path(__file__).resolve().parent
FEATURE_TOLERANCE = 1e-4   # largest difference per view, relative to the view's scale (the reference machine gave 9e-16)


def bad_channels(remarks):
    m = re.search(r"bad channels?\s*:?\s*([\d\s,]+)", remarks, re.I) if isinstance(remarks, str) else None
    return [int(t) for t in re.findall(r"\d+", m.group(1))] if m else []


def main(argv=None):
    import pandas as pd

    from dreamsystem import pipeline as P
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lode", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(HERE / "check_lode.json"))
    args = ap.parse_args(argv)
    t0 = time.time()
    P.configure(args.weights)
    root = Path(args.lode)
    ds = D.load()
    rec = pd.read_csv(root / "Records.csv", encoding="cp1252")
    rec = rec[rec["Experience"].notna()]
    groups, rows, excluded = [], [], []
    for p, pid in enumerate(ds.person_id):
        segs, ids = [], []
        for _, r in rec[rec["Subject ID"].astype(str) == pid].iterrows():
            fn = str(r["Filename"]).strip().lstrip("/")
            sid = f"dream-lode_{pid}_{r['Case ID']}"
            report = root / "Data" / "Reports" / (fn[:-4] + ".txt")
            if int(r["Experience"]) == 2 and (not report.exists() or report.stat().st_size == 0):
                excluded.append((sid, "dream report missing"))
                continue
            data, names, rate = P.read_edf(root / "Data" / "PSG" / fn)
            try:
                sample = P.prepare_recording(data, names, rate, 50.0, bad_channels(r["Remarks"]))
            except P.RecordingExcluded as e:
                excluded.append((sid, e.reason))
                continue
            segs.append(P.absolute_segment(sample))
            ids.append(sid)
        local = {s: k for k, s in enumerate(ids)}
        want = ds.sample_id[ds.rows(p)]
        missing = [s for s in want if s not in local]
        if missing:
            raise SystemExit(f"benchmark recordings not rebuilt: {missing}")
        groups.append((segs, [local[s] for s in want]))
        rows.append(ds.rows(p))
        print(f"{pid}: {len(segs)} usable recordings, {len(want)} benchmark recordings", flush=True)
    print(f"excluded as in the research ingestion: {len(excluded)}  ({', '.join(f'{s} {r}' for s, r in excluded)})", flush=True)
    ex = P.extract(groups, args.device, progress=lambda run: print(f"   decoder {run} done | seconds {time.time() - t0:.0f}", flush=True))
    x = np.zeros_like(ds.x)
    for e, r in zip(ex, rows):
        x[r] = P.feature_bank(e, ds.views, ds.x.shape[1])
    per_view = {}
    for v, blocks in ds.views.items():
        a, b = (np.concatenate([m[:, s:t] for s, t in blocks], 1) for m in (x, ds.x))
        per_view[v] = float(np.abs(a - b).max() / (np.abs(b).max() + 1e-12))
    cos = (x * ds.x).sum(1) / (np.linalg.norm(x, axis=1) * np.linalg.norm(ds.x, axis=1))
    rebuilt = D.score(dataclasses.replace(ds, x=x))
    shipped = D.score(ds)
    print()
    print("Largest difference from the shipped bank, relative to each view's scale:")
    print("   " + ", ".join(f"{v} {d:.1e}" for v, d in per_view.items()))
    print(f"Cosine between rebuilt and shipped feature rows: smallest {cos.min():.6f}, median {np.median(cos):.6f}")
    print()
    print(f"{'endpoint':52s} {'shipped bank':>16s} {'rebuilt bank':>16s}")
    for name in shipped:
        s, r = shipped[name], rebuilt[name]
        print(f"{name:52s} {s['correct']:6.1f}/{s['n']:3d} {s['score']:.3f}  {r['correct']:6.1f}/{r['n']:3d} {r['score']:.3f}")
    Path(args.out).write_text(json.dumps(dict(excluded=excluded, view_relative_difference=per_view, row_cosine_min=float(cos.min()), row_cosine_median=float(np.median(cos)),
                                              shipped={k: v["score"] for k, v in shipped.items()}, rebuilt={k: dict(v) for k, v in rebuilt.items()}), indent=1))
    bad_views = [str(v) for v, d in per_view.items() if not d <= FEATURE_TOLERANCE]
    bad_counts = [k for k in shipped if (rebuilt[k]["correct"], rebuilt[k]["n"]) != (shipped[k]["correct"], shipped[k]["n"])]
    passed = not bad_views and not bad_counts
    Path(args.out).write_text(json.dumps(dict(passed=passed, feature_tolerance=FEATURE_TOLERANCE, failed_views=bad_views, failed_endpoints=bad_counts, excluded=excluded,
                                              view_relative_difference=per_view, row_cosine_min=float(cos.min()), row_cosine_median=float(np.median(cos)),
                                              shipped={k: v["score"] for k, v in shipped.items()}, rebuilt={k: dict(v) for k, v in rebuilt.items()}), indent=1))
    print(f"\nwritten {Path(args.out).name} | seconds {time.time() - t0:.0f}")
    if not passed:
        print(f"PARITY FAILED: views beyond {FEATURE_TOLERANCE:g} relative difference: {bad_views or 'none'}; endpoints with different counts: {bad_counts or 'none'}")
        return 1
    print(f"PARITY PASSED: every view within {FEATURE_TOLERANCE:g} of the shipped bank and every endpoint count identical")
    return 0


if __name__ == "__main__":
    sys.exit(main())
