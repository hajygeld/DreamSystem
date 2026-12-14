"""Vendored from the research repository by scripts/build_release_pipeline.py - do not edit here.
Source: scripts/explore/n101_native_lib.py (build_views)"""
import numpy as np

from ._ensemble_contract import ensemble, unit

UNIV = ('reference', 'cross', 'weighted2', 'spectral', 'early', 'restored', 'ens_full', 'encoder', 'head_relations', 'window_mean', 'window_median', 'window_trimmed', 'window_recent', 'window_event', 'window_covariance')
POOLS = ('window_mean', 'window_median', 'window_trimmed', 'window_recent', 'window_event', 'window_covariance')
OWN = {'W': 0, 'N1': 0, 'N2': 1, 'N3': 1, 'REM': 2}


def build_views(heads, encoder, windows, offsets, corrected, person, F):
    """build_native_broad_features.main for the fifteen universal views. heads: 5 x n x 768 (e84, e127, e128 = run_e84s1, e84s2,
    e84s3); encoder: n x 2432; windows / offsets: per recording [n_windows, 768] and seconds before the segment end;
    corrected: five n x 768 resampling-corrected head means (run_e84, run_e127, run_e84s1, run_e84s2, run_e84s3)."""
    f = F["f6"]; heads = np.asarray(heads, float); n = heads.shape[1]

    def planes(x, filters=f):
        return [x @ filters[:, 2 * k:2 * k + 2] for k in range(3)]
    original = unit(sum(unit(h) for h in heads)); V = {}
    V["reference"] = planes(original)
    V["cross"] = planes(original, F["cross"])
    xs = [original @ F["spectral"][k] for k in ("picture", "n2n3", "rem")]
    V["weighted2"] = [x[:, :2] for x in xs]; V["spectral"] = xs
    V["early"] = planes(ensemble(heads, person, True))
    V["restored"] = planes(unit(sum(unit(np.asarray(m, float)) for m in corrected)))
    V["ens_full"] = [original]; V["encoder"] = [np.asarray(encoder, float)]
    pools = {name: [[], [], []] for name in POOLS}
    for w, off in zip(windows, offsets):
        w = np.asarray(w, float); denom = max(float(np.linalg.norm(w.mean(0))), 1e-30)
        for k in range(3):
            p = w @ f[:, 2 * k:2 * k + 2] / denom; mean = p.mean(0); trim = int(len(p) * .2); sorted_p = np.sort(p, axis=0)
            event = np.argsort(np.sum((p - mean) ** 2, axis=1))[-max(1, int(np.ceil(len(p) / 4))):]; cov = (p - mean).T @ (p - mean) / len(p)
            vals = dict(window_mean=mean, window_median=np.median(p, axis=0), window_trimmed=sorted_p[trim:len(p) - trim].mean(0),
                        window_recent=p[np.asarray(off) <= 10].mean(0), window_event=p[event].mean(0), window_covariance=np.array([cov[0, 0], np.sqrt(2) * cov[0, 1], cov[1, 1]]))
            for name, val in vals.items():
                pools[name][k].append(val)
    for name, xs_ in pools.items():
        V[name] = [np.stack(x) for x in xs_]
    V["head_relations"] = [x for h in heads for x in planes(h)]
    for name in UNIV:
        for x in V[name]:
            assert x.shape[0] == n and np.isfinite(x).all(), name
    return {name: [np.asarray(x, np.float64) for x in V[name]] for name in UNIV}
