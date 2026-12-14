"""What the system says about two nights of one person, next to what the blinded annotations of the two reports say.

    python demo.py                 list the people and how many nights each has
    python demo.py DL017           every pair of that person's nights
    python demo.py DL017 1 2       the statement for nights 1 and 2

The statement is produced from the two nights' EEG and the person's OTHER reports; the two reports themselves are used only
to check it. Report text is not part of this package: the check is against the blinded 0-3 annotations of each report."""
import sys

import dreamsystem as D
import numpy as np
from dreamsystem.data import DIMENSION_NAMES as NAMES
from dreamsystem.evaluate import _calibration, person_kernels


def main(argv):
    ds = D.load()
    if not argv:
        for p, pid in enumerate(ds.person_id):
            print(f"{pid}: {len(ds.rows(p))} nights ({', '.join(str(int(o)) for o in ds.order[ds.rows(p)])})")
        return 0
    if argv[0] not in ds.person_id:
        print(f"unknown person {argv[0]!r}; run without arguments for the list")
        return 2
    p = list(ds.person_id).index(argv[0])
    rows = ds.rows(p)
    order = ds.order[rows]
    if len(argv) < 3:
        loc = {int(r): k for k, r in enumerate(rows)}
        for a, b in zip(ds.pair_a, ds.pair_b):
            if int(a) in loc:
                print(f"nights {int(ds.order[a])} and {int(ds.order[b])} (stage {ds.stage[a]})")
        return 0
    try:
        a, b = (int(np.flatnonzero(order == float(n))[0]) for n in argv[1:3])
    except IndexError:
        print("no such night for this person; run with the person only to list the pairs")
        return 2
    if ds.stage[rows][a] != ds.stage[rows][b]:
        print("these two nights ended in different sleep stages; every result of the release is for two nights in the SAME stage. Run with the person only to list those pairs.")
        return 2
    kernels = person_kernels(ds, ds.operator @ ds.x, rows)
    support = _calibration(order, (a, b), "all_other_reports")
    w = D.ensemble_weights(kernels, ds.state[rows][[a]], support[None], np.array([[a, b]]))[0]
    said = ((w[0] - w[1]) @ ds.coords[rows][support]) @ ds.text_map[p]
    truth = (ds.ratings[rows][a] - ds.ratings[rows][b]) / ds.rating_sd[p]
    print(f"{argv[0]}: night {argv[1]} compared with night {argv[2]}, using the reports of the other {len(support)} nights")
    print("system's statement, largest first, against the blinded annotations of the two reports:")
    right = wrong = 0
    def judged(margin):  # the benchmark's rule: a zero margin is a tie, neither right nor wrong
        return "tie" if abs(margin) < 1e-12 else ("right" if margin > 0 else "wrong")
    for k in np.argsort(-np.abs(said)):
        name = NAMES[ds.rating_dims[k]]
        if abs(said[k]) < 1e-12:
            stated, verdict = "no change", "nothing stated"
        else:
            stated = "more" if said[k] > 0 else "less"
            if abs(truth[k]) < 1e-12:
                verdict = "no difference in the annotations"
            else:
                verdict = judged(said[k] * truth[k])
                right, wrong = right + (verdict == "right"), wrong + (verdict == "wrong")
        mark = "*" if k in D.SEEN else " "
        print(f"  {mark} {stated} {name:22s} [{verdict}]")
    seen = list(D.SEEN)
    print(f"single statements: {right} right, {wrong} wrong | overall direction of the content profile: {judged(said @ truth)}"
          f" | on what was seen (*): {judged(said[seen] @ truth[seen])}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
