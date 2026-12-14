"""Optional reconstruction of the morning bank from original LODE EDFs."""

from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from check_lode import bad_channels

from . import DATA


def sha(path):
    with path.open("rb") as handle:
        digest = hashlib.sha256()
        for block in iter(lambda: handle.read(1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def segments(ids, pipeline, folder):
    import pandas as pd

    records = pd.read_csv(folder / "Records.csv", encoding="cp1252")
    index = {}
    for _, r in records[records["Experience"].notna()].iterrows():
        key = f"dream-lode_{r['Subject ID']}_{r['Case ID']}"
        if key in index:
            raise ValueError("nonunique recording ID")
        index[key] = r
    result = []
    with ZipFile(folder / "Data.zip") as files, tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "one.edf"
        for key in ids:
            row = index[key]
            path.write_bytes(files.read("Data/PSG/" + str(row["Filename"]).strip().lstrip("/")))
            data, names, rate = pipeline.read_edf(path)
            sample = pipeline.prepare_recording(
                data, names, rate, 50.0, bad_channels(row["Remarks"])
            )
            result.append(([pipeline.absolute_segment(sample)], [0]))
    return result


def rebuild(ds, raw: tuple[Path, Path, str], bank, heads):
    from dreamsystem import pipeline

    folder, weights, device = raw
    meta = json.loads((DATA / "inputs.json").read_text(encoding="utf-8"))
    for filename in ("Records.csv", "Data.zip"):
        if sha(folder / filename) != meta["source"][filename]:
            raise ValueError(f"Unexpected source file: {filename}")
    pipeline.configure(weights)
    if pipeline.weights_identity() != meta["weights"]:
        raise ValueError("Different decoder identity")
    groups = segments(ds.sample_id, pipeline, folder)
    ex = pipeline.extract(groups, device=device, progress=lambda name: print(name, flush=True))
    x = np.stack([pipeline.feature_bank(item, ds.views, ds.x.shape[1])[0] for item in ex])
    h = np.stack([item["heads"][:, 0] for item in ex]).astype(float)
    for name, blocks in ds.views.items():
        cols = np.concatenate([np.arange(a, b) for a, b in blocks])
        limit = 1e-4 * np.max(abs(bank[:, cols])) + 1e-12
        np.testing.assert_allclose(x[:, cols], bank[:, cols], rtol=0, atol=limit, err_msg=name)
    np.testing.assert_allclose(h, heads, rtol=0, atol=1e-4 * np.max(abs(heads)) + 1e-12)
    print("Rebuilt 87 individual feature rows. Replaying from those new values.")
    return x, h
