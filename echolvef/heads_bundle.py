"""LVEF inference utilities."""
import numpy as np
from . import fusion as Fu








def load_bundle(path):
    d = np.load(path, allow_pickle=True)
    groups = {}
    for k in d.files:
        if '__' in k:
            base, i = k.split('__'); groups.setdefault(base, {})[int(i)] = d[k]
        else:
            groups[k] = d[k]
    out = {}
    for k, v in groups.items():
        if isinstance(v, dict):
            out[k] = tuple(v[i] for i in sorted(v))
        else:
            out[k] = v.item() if v.ndim == 0 else v
    return out


def _pred(head, X):
    coef, mu, sd = head
    return Fu.ridge_predict((X - mu) / sd, coef)


def _zs(raw, p):
    mu, sd, ym, ys = p
    return np.where(np.isfinite(raw), (raw - mu) / sd * ys + ym, np.nan)


def apply_bundle(b, Xa4c, Xa2c, have4, have2, gA_raw, gB_raw, mo_raw, pid, tp):
    """Per-exam features -> final LVEF. Reproduces the val pipeline exactly."""
    n = len(have4); both = have4 & have2
    app = np.full(n, np.nan)
    bi = np.where(both)[0]
    if len(bi):
        app[bi] = _pred(b['bi'], np.hstack([Xa4c[bi], Xa2c[bi]]))
    a4o = np.where((~both) & have4)[0]
    if len(a4o):
        app[a4o] = _pred(b['a4'], Xa4c[a4o])
    a2o = np.where((~both) & have2 & ~have4)[0]
    if len(a2o):
        app[a2o] = _pred(b['a2'], Xa2c[a2o])

    fin4 = np.all(np.isfinite(Xa4c), 1)
    low = np.full(n, np.nan); high = np.full(n, np.nan)
    if fin4.any():
        low[fin4] = _pred(b['low'], Xa4c[fin4]); high[fin4] = _pred(b['high'], Xa4c[fin4])

    zgA, zgB, zmo = _zs(gA_raw, b['gA']), _zs(gB_raw, b['gB']), _zs(mo_raw, b['mo'])
    fill = lambda s, bb: np.where(np.isfinite(s), s, bb)
    con = np.nanmean(np.vstack([fill(zgA, app), fill(zgB, app), fill(zmo, app)]), 0)
    base = np.where(both, (1 - b['w_biplane']) * app + b['w_biplane'] * con,
                    (1 - b['w_single']) * app + b['w_single'] * con)

    d, w = b['spec_d'], b['spec_w']; p = base.copy()
    for i in np.where(~both)[0]:
        if np.isfinite(low[i]) and low[i] < base[i] - d and low[i] < 55:
            p[i] = (1 - w) * base[i] + w * low[i]
        elif np.isfinite(high[i]) and high[i] > base[i] + d and high[i] > 65:
            p[i] = (1 - w) * base[i] + w * high[i]
    v3 = np.clip(p, 0, 100)

    bi_pred = np.where(both, v3, np.nan)
    final = Fu._apply_psa(pid, tp, both, v3, bi_pred, b['psa_mode'], b['psa_alpha'])
    return np.clip(final, 0, 100)


