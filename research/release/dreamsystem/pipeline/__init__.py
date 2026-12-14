"""Dream System, raw-recording stage: from headband EDF files and dream reports to the inputs of the frozen reader.

Needs PyTorch, braindecode, SciPy, MNE and transformers (requirements-pipeline.txt), a GPU for reasonable speed, and the
five decoder checkpoints, which are not part of the release folder (PIPELINE.md). Modules whose names start with an
underscore are copied from the research code by its build script and are not edited by hand; the others wire them
together.

    from dreamsystem import pipeline as P
    P.configure("/path/to/decoders")
    data, names, rate = P.read_edf("night01.edf")
    segment = P.absolute_segment(P.prepare_recording(data, names, rate, line_freq_hz=50))
"""
from . import assets
from .assets import RUNS, configure, filters, weights_identity
from .extract import extract, extract_person, feature_bank
from .recording import ARTIFACTS, PREPROCESSING, RecordingExcluded, absolute_segment, prepare_recording, read_edf

__all__ = ["RUNS", "ARTIFACTS", "PREPROCESSING", "RecordingExcluded", "assets", "configure", "filters", "weights_identity", "read_edf", "prepare_recording",
           "absolute_segment", "extract", "extract_person", "feature_bank"]
