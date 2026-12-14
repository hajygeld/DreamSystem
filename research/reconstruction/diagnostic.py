"""Withheld-answer diagnostic only. These quantities must never enter a prediction."""

import numpy as np

TOL = 1e-10


def reachable(prior, delta):
    """Can a positive multiplier place this field at a (possibly tied) maximum?

    For each rival j solve g * (delta_i - delta_j) >= prior_j - prior_i.
    Each rival contributes a lower bound, upper bound or constant constraint.
    This function has no target information.
    """
    if (
        prior.shape != delta.shape[-2:]
        or not np.isfinite(prior).all()
        or not np.isfinite(delta).all()
    ):
        raise ValueError("invalid score arrays")
    gap = prior[..., None, :] - prior[..., :, None]
    diff = delta[..., :, None] - delta[..., None, :]
    gap = np.where(abs(gap) <= TOL, 0.0, gap)
    diff = np.where(abs(diff) <= TOL, 0.0, diff)
    possible = ~((diff == 0) & (gap > 0)).any(-1)
    bound = np.divide(gap, diff, out=np.zeros_like(diff), where=diff != 0)
    low = np.where(diff > 0, bound, 0.0).max(-1)
    high = np.where(diff < 0, bound, np.inf).min(-1)
    return possible & (high > 0) & (high >= low)


def compare(values, actual):
    if len(values) != 99:
        raise ValueError("wrong control count")
    return {"mean": float(values.mean()), "p": float((1 + (values >= actual).sum()) / 100)}


def analyze(prior, runs, truth, previous, use):
    def winner(x):
        return (x >= x.max(-1, keepdims=True) - TOL).argmax(-1)

    rows = np.arange(len(truth))
    diary = truth[rows, winner(prior)]
    guessed = winner(runs[0])
    correct = truth[rows, guessed]
    opportunity = use & ~diary & truth.any(-1)
    options = reachable(prior, runs - prior)
    if np.any(~options[0, rows, guessed] & opportunity & correct):
        raise ValueError("observed rescue missing from reachable set")
    could = (options & truth).any(-1) & opportunity
    totals = could.sum(1)
    original = int(totals[0])
    return {
        "n": int(use.sum()),
        "no_supported_option": int((use & ~truth.any(-1)).sum()),
        "personal_mean": int((diary & use).sum()),
        "opportunities": int(opportunity.sum()),
        "repeat_opportunities": int((opportunity & (truth & previous).any(-1)).sum()),
        "rescued": int((correct & opportunity).sum()),
        "lost": int((~correct & diary & use).sum()),
        "reachable_rescues": original,
        "inaccessible": int(opportunity.sum() - original),
        "shuffle": compare(totals[1:199:2], original),
        "shift": compare(totals[2:199:2], original),
        "timing": compare(totals[199:], original),
    }
