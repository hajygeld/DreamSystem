"""Where the raw-recording stage finds its fixed files.

Shipped in the release (data/): the architecture configuration of the REVE encoder, the fixed filters and text-to-image
bridge of the reader (pipeline_assets.npz), and the SHA-256 of the five released decoder checkpoints (decoders.json).
Not shipped: the checkpoints themselves (about 1.5 GB each), expected at <weights>/<run>/best.pt and checked against
those hashes; and the REVE electrode-position bank, fetched by braindecode on first use and checked by its SHA-256."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from . import _decoder

DATA = Path(__file__).resolve().parents[2] / "data"
RUNS = ("run_e84", "run_e127", "run_e84s1", "run_e84s2", "run_e84s3")  # the order every five-decoder array uses
RELEASED = {r: v["sha256"] for r, v in json.loads((DATA / "decoders.json").read_text())["runs"].items()}
# The REVE electrode-position bank is not redistributed here (its repository states no licence). braindecode fetches it
# from https://huggingface.co/brain-bzh/reve-positions into its cache on first use; this is the file the results used.
POSITIONS_SHA256 = "f62ca8d7dd4b88e1422ea17348440a41ed0b73b9ff7d12c3b1229492c9b448a5"
_STATE = {"weights": None, "identity": None}
_MARK = ".dreamsystem_verified.json"


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def _hashes(folder):
    """SHA-256 of every checkpoint, remembered in a small note beside the weights (per file size and modification time)
    so the 7.5 GB are read once."""
    mark = folder / _MARK
    try:
        known = json.loads(mark.read_text())
    except (OSError, ValueError):
        known = {}
    out, changed = {}, False
    for r in RUNS:
        st = (folder / r / "best.pt").stat()
        stamp = f"{st.st_size}:{st.st_mtime_ns}"
        if known.get(r, {}).get("stamp") != stamp:
            known[r] = dict(stamp=stamp, sha256=_sha256(folder / r / "best.pt"))
            changed = True
        out[r] = known[r]["sha256"]
    if changed:
        try:
            mark.write_text(json.dumps(known, indent=1))
        except OSError:
            pass
    return out


def positions_file():
    """The REVE electrode-position bank in braindecode's cache, fetched on first use and checked against POSITIONS_SHA256."""
    from mne.datasets.utils import _get_path
    path = Path(_get_path(None, "REVE_POSITIONS_PATH", "REVE positions")) / "reve_positions.json"
    if not path.exists():
        from braindecode.models.reve import RevePositionBank
        RevePositionBank()          # downloads into the same cache
    got = _sha256(path)
    if got != POSITIONS_SHA256:
        raise ValueError(f"{path}: SHA-256 {got} is not the position bank the results were computed with ({POSITIONS_SHA256}); "
                         "delete the file to fetch it again")
    return path


def configure(weights=None, allow_other_weights=False):
    """Point the stage at the decoder checkpoints (argument, or the DREAMSYSTEM_WEIGHTS environment variable). They must
    be the released ones (SHA-256 in data/decoders.json) unless allow_other_weights is set. Called with no folder, it
    leaves an earlier configuration in place."""
    weights = weights or os.environ.get("DREAMSYSTEM_WEIGHTS")
    if "positions" not in _decoder.ASSETS:
        _decoder.ASSETS.update(reve_config=str(DATA / "reve_config.json"), positions=str(positions_file()))
    if weights is not None:
        folder = Path(weights)
        missing = [r for r in RUNS if not (folder / r / "best.pt").exists()]
        if missing:
            raise FileNotFoundError(f"decoder checkpoints not found under {weights}: {missing} (expected <weights>/<run>/best.pt)")
        identity = _hashes(folder)
        other = [r for r in RUNS if identity[r] != RELEASED[r]]
        if other and not allow_other_weights:
            raise ValueError(f"{other}: not the released decoder checkpoints (SHA-256 differs from data/decoders.json)")
        _STATE.update(weights=folder, identity=identity)
    return _STATE["weights"]


def weights_identity():
    """SHA-256 of the configured checkpoints, in RUNS order (the released ones if none are configured)."""
    ident = _STATE["identity"] or RELEASED
    return [ident[r] for r in RUNS]


def checkpoint(run):
    if _STATE["weights"] is None:
        raise RuntimeError("call dreamsystem.pipeline.configure(<folder with the decoder checkpoints>) first")
    return _STATE["weights"] / run / "best.pt"


def filters():
    """The reader's fixed filters, as the research code's load_filters returns them."""
    with np.load(DATA / "pipeline_assets.npz") as z:
        return dict(f6=z["f6"], axes=z["axes"], offset=z["offset"], cross=z["cross"], spectral=dict(picture=z["spectral_picture"], n2n3=z["spectral_n2n3"], rem=z["spectral_rem"]),
                    bridge=dict(mx=z["bridge_mx"], my=z["bridge_my"], W=z["bridge_W"]))


configure()
