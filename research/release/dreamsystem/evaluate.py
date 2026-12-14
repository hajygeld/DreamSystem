"""The endpoints of the release, each computed from the shipped inputs with the frozen reader.

Every endpoint is a pure function of (dataset, assignment): `assignment` is a permutation of the 87 recordings saying
which recording's EEG is placed on which night. The identity gives the observed score; the reassignment controls shuffle
the EEG among a person's own nights of the same sleep stage and session and recompute everything, including the nuisance
step. No report of a scored night is ever in its own calibration set."""
import numpy as np

from .core import ensemble_weights, view_kernels
from .data import SEEN

CONDITIONS = ("all_other_reports", "earlier_reports_only")


def person_kernels(ds, residual, rows):
    """All kernels of one person from the (possibly reassigned) residualised feature bank."""
    return {view: view_kernels([residual[rows][:, a:b] for a, b in blocks], ds.order[rows], ds.stage[rows]) for view, blocks in ds.views.items()}


def _batched(kernels, state, items):
    """items: list of (queries tuple, support array), all local to one person. Yields (item index, weights [q, k])."""
    by_shape = {}
    for n, (q, s) in enumerate(items):
        by_shape.setdefault((len(q), len(s)), []).append(n)
    for ns in by_shape.values():
        q = np.array([items[n][0] for n in ns])
        s = np.stack([items[n][1] for n in ns])
        w = ensemble_weights(kernels, state[q[:, 0]], s, q)
        for b, n in enumerate(ns):
            yield n, w[b]


def _hit(margin):
    return 0.5 if abs(margin) < 1e-12 else float(margin > 0)


def _calibration(order, exclude, condition):
    """Indices of a person's recordings whose reports are known when reading the recordings in `exclude`."""
    others = np.array([k for k in range(len(order)) if k not in exclude], int)
    if condition == "all_other_reports":
        return others
    return others[order[others] < min(order[e] for e in exclude)]


def score(ds, assignment=None):
    """All endpoints under one assignment of EEG to nights. Returns {name: (value, count)} with exact counts."""
    perm = np.arange(len(ds.x)) if assignment is None else np.asarray(assignment)
    residual = ds.operator @ ds.x[perm]
    acc = {}

    def add(name, values):
        acc.setdefault(name, []).append(np.asarray(values, float))
    for p in range(ds.n_people):
        rows = ds.rows(p)
        local = {int(r): k for k, r in enumerate(rows)}
        kernels = person_kernels(ds, residual, rows)
        order, state = ds.order[rows], ds.state[rows]
        coords = ds.coords[rows]
        emb = ds.embedding[rows]
        rated = ds.ratings[rows] / ds.rating_sd[p]
        tmap = ds.text_map[p]
        pairs = [(local[int(a)], local[int(b)]) for a, b in zip(ds.pair_a, ds.pair_b) if int(a) in local]
        for cond in CONDITIONS:
            # --- two nights: which report belongs to which night, and how the two dreams differed
            items = [((a, b), _calibration(order, (a, b), cond)) for a, b in pairs]
            items = [(q, s) for q, s in items if len(s) >= 2]
            match, words, seen = [], [], []
            for n, w in _batched(kernels, state, items):
                (a, b), s = items[n]
                coef = w[0] - w[1]
                said = coef @ coords[s]                      # predicted difference on the two coordinates
                match.append(_hit(said @ (coords[a] - coords[b])))
                truth = rated[a] - rated[b]                  # difference between the two reports' blinded annotations
                profile = said @ tmap                        # the same prediction as a ten-dimension content profile
                if np.abs(truth).sum() > 1e-12:
                    words.append(_hit(profile @ truth))
                if np.abs(truth[list(SEEN)]).sum() > 1e-12:
                    seen.append(_hit(profile[list(SEEN)] @ truth[list(SEEN)]))
            add(f"pair_matching/{cond}", match)
            add(f"pair_profile_ten/{cond}", words)
            add(f"pair_profile_seen/{cond}", seen)
            # --- one night: does the EEG part point toward the night's departure from the known reports' mean
            items = [((q,), _calibration(order, (q,), cond)) for q in range(len(rows))]
            items = [(q, s) for q, s in items if len(s) >= 2]
            night, night_full = [], []
            for n, w in _batched(kernels, state, items):
                (q,), s = items[n]
                night.append(_hit((w[0] @ (coords[s] - coords[s].mean(0))) @ (coords[q] - coords[s].mean(0))))
                night_full.append(_hit((w[0] @ (emb[s] - emb[s].mean(0))) @ (emb[q] - emb[s].mean(0))))
            add(f"single_night/{cond}", night)
            add(f"single_night_full_report/{cond}", night_full)
    out = {}
    for name, per in acc.items():
        per = [v for v in per if len(v)]
        allv = np.concatenate(per)
        out[name] = dict(score=float(allv.mean()), correct=float(allv.sum()), n=int(len(allv)), by_people=float(np.mean([v.mean() for v in per])), people=len(per))
    return out


def reassignment(ds, kind, rng):
    """A control assignment: EEG moved among each person's own nights of the same stage and session.
    kind 'shuffle' = free permutation; 'shift' = circular shift in recorded order (zero shift allowed)."""
    perm = np.arange(len(ds.x))
    for c in np.unique(ds.cell):
        idx = np.flatnonzero(ds.cell == c)
        if len(idx) > 1:
            idx = idx[np.argsort(ds.order_key[idx], kind="stable")]
            perm[idx] = rng.permutation(idx) if kind == "shuffle" else np.roll(idx, rng.integers(len(idx)))
    return perm


def controls(ds, n=200, seed=20261116, progress=None):
    """n shuffles and n shifts. Returns {kind: {name: array of control scores}}."""
    out = {}
    for k, kind in enumerate(("shuffle", "shift")):
        rng = np.random.default_rng([seed, k])
        draws = []
        for it in range(n):
            draws.append(score(ds, reassignment(ds, kind, rng)))
            if progress and (it + 1) % progress == 0:
                print(f"   {kind} controls {it + 1} / {n}", flush=True)
        out[kind] = {name: np.array([d[name]["score"] for d in draws]) for name in draws[0]} if draws else {}
    return out


def p_value(observed, control):
    """Share of control scores at or above the observed one (with the +1 correction)."""
    control = np.asarray(control, float)
    return float((1 + (control >= observed - 1e-12).sum()) / (1 + len(control)))


def calibration_curve(ds, budgets=(2, 4, 6), draws=20, seed=20261116, min_nights=8):
    """Pair matching against the number of known reports, on identical people and pairs: for every person with at least
    `min_nights` recordings and every pair, `draws` random calibration sets of each size drawn from the other nights."""
    residual = ds.operator @ ds.x
    rng = np.random.default_rng(seed)
    hits = {k: [] for k in budgets}
    people = 0
    for p in range(ds.n_people):
        rows = ds.rows(p)
        if len(rows) < min_nights:
            continue
        people += 1
        local = {int(r): k for k, r in enumerate(rows)}
        kernels = person_kernels(ds, residual, rows)
        order, state, coords = ds.order[rows], ds.state[rows], ds.coords[rows]
        pairs = [(local[int(a)], local[int(b)]) for a, b in zip(ds.pair_a, ds.pair_b) if int(a) in local]
        for k in budgets:
            items = []
            for a, b in pairs:
                others = _calibration(order, (a, b), "all_other_reports")
                items += [((a, b), np.sort(rng.choice(others, k, replace=False))) for _ in range(draws)]
            for n, w in _batched(kernels, state, items):
                (a, b), s = items[n]
                hits[k].append(_hit(((w[0] - w[1]) @ coords[s]) @ (coords[a] - coords[b])))
    return {k: dict(score=float(np.mean(v)), n=len(v) // draws, people=people) for k, v in hits.items()}


def statement_predictions(ds, cond, ratings=None, beta=1.0, people=None):
    """Per person, the description-level statements for every readable night: (rows, diary-alone, diary+EEG, truth),
    each [nights, 10] booleans. One statement per content dimension: 'clearly present' (blinded annotation >= 2) or not.
    DIARY ALONE states 'present' when the dimension was clearly present in more than half of the night's calibration
    reports; DIARY + EEG adds beta x the standardised EEG part to the diary's log-odds.

    Held-out rule: everything used for night n comes from the reports of n's own calibration set C_n - the diary rate,
    the EEG part, AND the scale the EEG part is standardised by, which is the spread of the EEG parts of the person's
    other nights m, each computed from C_n without m. (Release 0.1.0 standardised by other nights' parts computed from
    their own calibration sets, which contain night n's report: a label leak found in review.)"""
    residual = ds.operator @ ds.x
    out = []
    for p in (range(ds.n_people) if people is None else people):
        rows = ds.rows(p)
        kernels = person_kernels(ds, residual, rows)
        order, state = ds.order[rows], ds.state[rows]
        present = ((ds.ratings if ratings is None else ratings)[rows] >= 2).astype(float)
        items = [((q,), _calibration(order, (q,), cond)) for q in range(len(rows))]
        items = [(q, s) for q, s in items if len(s) >= 2]
        if len(items) <= 2:
            continue
        eeg = np.zeros((len(items), present.shape[1]))
        rate = np.zeros_like(eeg)
        truth = np.zeros_like(eeg)
        for n, w in _batched(kernels, state, items):
            (q,), s = items[n]
            eeg[n] = w[0] @ (present[s] - present[s].mean(0))
            rate[n] = (present[s].sum(0) + 0.5) / (len(s) + 1)
            truth[n] = present[q]
        # the scale for night n: EEG parts of the other readable nights m, each from C_n without m
        sub, owner = [], []
        for n, ((q,), s) in enumerate(items):
            for (m,), _ in items:
                if m != q:
                    sm = s[s != m]
                    if len(sm) >= 2:
                        sub.append(((m,), sm))
                        owner.append(n)
        parts = [[] for _ in items]
        for k, w in _batched(kernels, state, sub):
            (m,), sm = sub[k]
            parts[owner[k]].append(w[0] @ (present[sm] - present[sm].mean(0)))
        z = np.zeros_like(eeg)
        for n in range(len(items)):
            if len(parts[n]) >= 2:
                z[n] = eeg[n] / (np.std(parts[n], axis=0) + 1e-9)
        logit = np.log(rate / (1 - rate))
        out.append((rows[[q for (q,), _ in items]], rate > 0.5, (logit + beta * z) > 0, truth > 0.5))
    return out


def statement_test(ds, beta=1.0):
    """The description-level test on the six 'seen' dimensions: does adding the EEG part to the diary make single-night
    statements more often right than the diary alone? (statement_predictions gives the held-out rule.)"""
    out = {}
    for cond in CONDITIONS:
        per = statement_predictions(ds, cond, beta=beta)
        base_, eeg_, truth_ = (np.concatenate([v[k] for v in per])[:, list(SEEN)] for k in (1, 2, 3))
        flipped = base_ != eeg_
        out[cond] = dict(statements=int(truth_.size), diary_alone=float((base_ == truth_).mean()), diary_plus_eeg=float((eeg_ == truth_).mean()),
                         became_right=int((flipped & (eeg_ == truth_)).sum()), became_wrong=int((flipped & (base_ == truth_)).sum()))
    return out
