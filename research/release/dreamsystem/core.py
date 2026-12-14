"""Dream System, frozen reader: from the EEG features of a person's recordings to calibration weights.

Nothing in this module sees a dream report. Given the feature vectors of one person's recordings it builds, for every
EEG view, four similarity kernels between recordings; for a recording to be read (the query) and a set of that person's
other recordings whose reports are known (the calibration set), nine fixed rules turn each kernel into weights over the
calibration recordings; the weights of all views, kernels and rules are averaged. The output for the query is then
`weights @ (known reports - their mean)` in whatever report space the caller supplies.

The functions `relation`, `normalize_relation` and `query_weights` are the project's frozen implementations
(scripts/explore/native_broad_grid.py and native_broad_consensus.py, 2026-11-14), reproduced here unchanged in behaviour;
`ensemble_weights` is the fixed 'all-view' ensemble (configuration 61 of that study: fifteen views, mean pooling)."""
import numpy as np

KERNELS = ("cosine", "dot", "gaussian", "bounded")
SOLVERS = ("linear", "conditional_0.1", "conditional_1", "conditional_10", "softmax_0.5", "softmax_1", "softmax_2", "nearest_1", "nearest_2")


def relation(x, order, stage, kind):
    """Similarity between a person's recordings for one feature block, with the part explained by how far apart the
    recordings are in time, and by a difference in sleep stage, regressed out. Returns a symmetric [n, n] matrix."""
    x = np.asarray(x, float)
    x = x - x.mean(0)
    n = len(x)
    i, j = np.triu_indices(n, 1)
    if kind == "cosine":
        z = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-9)
        k = z @ z.T
    elif kind == "dot":
        k = x @ x.T
    elif kind == "bounded":
        energy = np.sum(x * x, 1)
        z = x / (np.sqrt(energy + np.median(energy))[:, None] + 1e-9)
        k = z @ z.T
    elif kind == "gaussian":
        sq = np.sum(x * x, 1)
        d = np.maximum(sq[:, None] + sq[None] - 2 * x @ x.T, 0)
        positive = d[i, j][d[i, j] > 1e-30]
        scale = float(np.median(positive)) if len(positive) else 1.0
        k = np.exp(-d / (2 * scale))
    else:
        raise ValueError(f"unknown kernel {kind!r}")
    design = np.c_[np.ones(len(i)), np.abs(order[i] - order[j]), stage[i] != stage[j]]
    design[:, 1] /= max(float(design[:, 1].std()), 1e-9)
    s = k[i, j].copy()
    s -= design @ np.linalg.lstsq(design, s, rcond=None)[0]
    s /= max(float(s.std()), 1e-9)
    r = np.zeros((n, n))
    r[i, j] = r[j, i] = s
    return r


def normalize_relation(r):
    i, j = np.triu_indices(r.shape[-1], 1)
    return r / np.maximum(np.std(r[..., i, j], axis=-1), 1e-9)[..., None, None]


def view_kernels(parts, order, stage):
    """Kernels of one EEG view. `parts` is the list of feature blocks of the view for one person's recordings.
    Returns {kernel name: array [3, n, n]} - one matrix per sleep-state plane (wake / light sleep, N2-N3, REM)."""
    n = len(parts[0])
    out = {}
    for kind in KERNELS:
        rs = [relation(x, order, stage, kind) for x in parts]
        if len(rs) == 1:
            out[kind] = np.stack(rs * 3)
        elif len(rs) == 3:
            out[kind] = np.stack(rs)
        elif len(rs) == 15:  # five decoders x three planes
            out[kind] = normalize_relation(np.mean(np.stack(rs).reshape(5, 3, n, n), axis=0))
        else:
            raise ValueError(f"a view must have 1, 3 or 15 parts, not {len(rs)}")
    return out


def query_weights(planes, state, support, queries):
    """The nine calibration rules. planes [3, n, n]; state [b] plane index of each batch item; support [b, k] calibration
    recordings; queries [b, q] recordings to read. Returns [9, b, q, k]. No report enters."""
    r = np.asarray(planes, float)
    state = np.asarray(state, int)
    s = np.asarray(support, int)
    q = np.asarray(queries, int)
    if s.ndim != 2 or q.ndim != 2 or len(s) != len(q) or state.shape != (len(s),):
        raise ValueError("aligned support / query batches required")
    k = s.shape[1]
    c = np.eye(k) - np.ones((k, k)) / k
    a = r[state[:, None, None], q[:, :, None], s[:, None, :]]
    ss = r[state[:, None, None], s[:, :, None], s[:, None, :]]
    h = c @ ss @ c
    h = (h + h.transpose(0, 2, 1)) / 2
    ev, vec = np.linalg.eigh(h)
    shift = np.maximum(0, -ev[:, 0])
    basis = (a - ss.mean(1)[:, None]) @ c @ vec
    out = [a @ c / k]
    for ridge in (0.1, 1.0, 10.0):
        out.append((basis / (ev + shift[:, None] + ridge)[:, None]) @ vec.transpose(0, 2, 1) @ c)
    for temperature in (0.5, 1.0, 2.0):
        z = a / temperature
        w = np.exp(z - z.max(-1, keepdims=True))
        w /= w.sum(-1, keepdims=True)
        out.append(w @ c)
    for nearest in (1, 2):
        count = min(nearest, k)
        w = np.zeros_like(a)
        np.put_along_axis(w, np.argsort(a, axis=-1, kind="stable")[..., -count:], 1 / count, axis=-1)
        out.append(w @ c)
    return np.stack(out)


def ensemble_weights(kernels, state, support, queries):
    """The frozen all-view ensemble. kernels {view: {kernel: [3, n, n]}}. Returns [b, q, k]: for every query the weight of
    every calibration recording, centred over the calibration set."""
    total = 0.0
    for view in kernels:
        w = np.concatenate([query_weights(kernels[view][kind], state, support, queries) for kind in KERNELS])
        w /= np.maximum(np.abs(w).sum(-1, keepdims=True), 1e-12)
        v = w.mean(0)
        total = total + (v - v.mean(-1, keepdims=True))
    return total / len(kernels)
