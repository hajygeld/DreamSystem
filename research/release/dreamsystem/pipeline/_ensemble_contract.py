# Vendored unchanged from scripts/explore/native_ensemble_contract.py (research repository) by scripts/build_release_pipeline.py - do not edit here.
"""Explicitly separate the two noncommuting ensemble contracts."""
import numpy as np


def unit(x):
    x=np.asarray(x,float)
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-30)


def ensemble(heads,person,early):
    h=np.asarray(heads,float).copy()
    person=np.asarray(person)
    if h.ndim!=3 or h.shape[1]!=len(person) or not np.isfinite(h).all():
        raise ValueError('Finite head/record/feature array and aligned people required')
    if early:
        for p in sorted(set(person)):
            ix=np.flatnonzero(person==p)
            h[:,ix]-=h[:,ix].mean(1,keepdims=True)
    return unit(unit(h).sum(0))
