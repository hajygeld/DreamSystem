"""Dream System - release package (2026-11-16): the frozen reader and the endpoints behind the headband results."""
from .core import KERNELS, SOLVERS, ensemble_weights, query_weights, relation, view_kernels
from .data import SEEN, Headband, load
from .evaluate import CONDITIONS, calibration_curve, controls, p_value, reassignment, score, statement_test

__version__ = "0.1.1"  # 0.1.1: description-level test made strictly held-out; raw-recording stage and new-person reading added
__all__ = ["KERNELS", "SOLVERS", "SEEN", "CONDITIONS", "Headband", "load", "relation", "view_kernels", "query_weights", "ensemble_weights",
           "score", "controls", "reassignment", "p_value", "calibration_curve", "statement_test"]
