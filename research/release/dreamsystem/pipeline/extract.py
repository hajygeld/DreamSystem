"""From people's segments to the feature bank: the five frozen decoders and the fifteen views.

Follows the research extraction exactly (geometry_head.build for the pooled outputs and encoder feature,
extract_window_heads for the per-window ensemble, extract_resampling_contract for the resampled outputs; same windows,
batches and precision), so that the bank equals the one the reviewed results were computed on."""
import numpy as np

from . import _decoder
from ._ensemble_contract import unit
from ._resampling import forward as resampled_forward
from ._views import build_views
from .assets import RUNS, checkpoint, filters
from .recording import MIN_READ_SAMPLES

WINDOW = 200  # samples: 2 s at 100 Hz


def amp_windows(x):
    """[channels, samples] in person-amplitude units -> [windows, channels, 200]: 2-s windows at 1-s hop, each channel
    median-centred and clamped at +-10, never rescaled."""
    w = np.stack([x[:, s:s + WINDOW] for s in range(0, x.shape[1] - WINDOW + 1, 100)])
    return np.clip(w - np.median(w, -1, keepdims=True), -10, 10).astype(np.float32)


def typical_amplitude(segments, min_samples=0):
    """The person's typical amplitude per channel: the median over the person's recordings of each recording's robust
    spread (uses no report). The per-window pass of the research code counted only segments of at least 10 s."""
    amp = {}
    for x, names in segments:
        if x.shape[1] < min_samples:
            continue
        mad = 1.4826 * np.median(np.abs(x - np.median(x, 1, keepdims=True)), 1) + 1e-6
        for n, a in zip(names, mad):
            amp.setdefault(n, []).append(a)
    return {n: float(np.median(v)) for n, v in amp.items()}


def _load_decoder(run, positions, device):
    import torch
    from torch import nn

    class Decoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = _decoder.ReveEncoder(positions, seconds=2)
            self.head = _decoder.Head(self.enc.out_dim, 768)
    model = Decoder()
    state = torch.load(checkpoint(run), map_location="cpu", weights_only=True)
    state = {k: v for k, v in state.items() if k != "enc.pos" and not k.startswith("pair.")}
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected or set(missing) - {"enc.pos"}:
        raise ValueError(f"{run}: checkpoint does not match the decoder (missing {missing}, unexpected {unexpected})")
    return model.to(device).eval()


def _prepare(segments, use):
    typical = typical_amplitude(segments)
    typical_w = typical_amplitude(segments, min_samples=1000)
    out = []
    for i in use:
        x, names = segments[i]
        if x.shape[1] < MIN_READ_SAMPLES:
            raise ValueError(f"recording {i}: only {x.shape[1] / 100:.0f} s of usable segment; at least {MIN_READ_SAMPLES / 100:.0f} s are needed")
        out.append(dict(names=tuple(names), sig=(x / np.array([typical[n] for n in names])[:, None]).astype(np.float32),
                        sig16=(x / np.array([typical_w[n] for n in names])[:, None]).astype(np.float16).astype(np.float32)))
    return out


def extract(groups, device="cuda", progress=None):
    """groups: for each person, (segments, use) - segments = EVERY usable recording of that person as (signal, channel
    names) from recording.absolute_segment, use = indices of the recordings to read (all of them inform the person's
    typical amplitude). Each decoder is loaded once. Returns, per person, dict(heads [5, n, 768], feat [n, 2432],
    windows [n] of [w, 768] float16, offsets [n] of [w], corrected [5][n, 768])."""
    import torch
    items = [_prepare(seg, use) for seg, use in groups]
    pos = {}
    for person in items:
        for it in person:
            if it["names"] not in pos:
                pos[it["names"]] = _decoder.reve_positions(list(it["names"]))
    out = [dict(heads=[], feat=None, acc=[None] * len(p), corrected=[]) for p in items]
    for run in RUNS:
        model = _load_decoder(run, next(iter(pos.values())), device)
        for person, res in zip(items, out):
            hs, ms, fs_all = [], [], []
            for a, it in enumerate(person):
                model.enc.pos = pos[it["names"]].to(device)
                w = amp_windows(it["sig"])
                with torch.no_grad():
                    fs, hh = [], []
                    for j in range(0, len(w), 64):
                        with torch.autocast(device, dtype=torch.bfloat16):
                            f = model.enc(torch.from_numpy(w[j:j + 64]).to(device))
                            h = model.head(f)
                        fs.append(f.float().cpu().numpy())
                        hh.append(h.float().cpu().numpy())
                    h = np.concatenate(hh)
                    hs.append((h / np.linalg.norm(h, axis=1, keepdims=True)).mean(0))
                    if run == RUNS[0]:
                        fs_all.append(np.concatenate(fs).mean(0))
                    w16 = amp_windows(it["sig16"])   # the per-window pass read a half-precision copy
                    zz = []
                    for j in range(0, len(w16), 64):
                        with torch.autocast(device, dtype=torch.bfloat16):
                            zz.append(model.head(model.enc(torch.from_numpy(w16[j:j + 64]).to(device))).float().cpu().numpy())
                    zw = np.concatenate(zz)
                    zw /= np.linalg.norm(zw, axis=1, keepdims=True)
                    res["acc"][a] = zw if res["acc"][a] is None else res["acc"][a] + zw
                with torch.inference_mode():
                    zz = []
                    for j in range(0, len(w), 16):
                        with torch.autocast(device, dtype=torch.bfloat16):
                            zz.append(model.head(resampled_forward(model.enc, torch.from_numpy(w[j:j + 16]).to(device))).float().cpu().numpy())
                    ms.append(unit(np.concatenate(zz)).mean(0))
            res["heads"].append(np.stack(hs).astype(np.float32))
            res["corrected"].append(np.stack(ms))
            if run == RUNS[0]:
                res["feat"] = np.stack(fs_all).astype(np.float32)
        del model
        if device != "cpu":
            torch.cuda.empty_cache()
        if progress:
            progress(run)
    results = []
    for person, res in zip(items, out):
        offsets = [np.array([(it["sig"].shape[1] - (t + WINDOW)) / 100.0 for t in range(0, it["sig"].shape[1] - WINDOW + 1, 100)], np.float32) for it in person]
        results.append(dict(heads=np.stack(res["heads"]), feat=res["feat"], windows=[(a / len(RUNS)).astype(np.float16) for a in res["acc"]], offsets=offsets,
                            corrected=res["corrected"]))
    return results


def extract_person(segments, use, device="cuda"):
    """extract() for one person."""
    return extract([(segments, use)], device)[0]


def feature_bank(ex, views, n_columns):
    """The reader's feature bank [n, n_columns] for ONE person's extracted recordings, in the column layout `views`
    (view name -> list of [start, stop) blocks; Headband.views of the shipped inputs). The 'early' view centres the
    decoders' outputs over the recordings given here, as the research bank did over each person's benchmark recordings."""
    n = ex["heads"].shape[1]
    V = build_views(ex["heads"], ex["feat"], [w.astype(float) for w in ex["windows"]], ex["offsets"], ex["corrected"], np.repeat("person", n), filters())
    x = np.zeros((n, n_columns))
    for name, blocks in views.items():
        if len(blocks) != len(V[name]):
            raise ValueError(f"view {name}: {len(V[name])} parts, layout has {len(blocks)}")
        for (a, b), part in zip(blocks, V[name]):
            x[:, a:b] = part
    return x
