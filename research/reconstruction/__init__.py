"""Exploratory detail reader, separate from the frozen comparison model."""

import numpy as np

TOL = 1e-10


def winner(scores):
    """Choose the first field within the diagnostic's absolute tie tolerance."""
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite detail scores")
    return (scores >= scores.max(axis=-1, keepdims=True) - TOL).argmax(axis=-1)
